"""Document Index File Watcher — monitors drop and indexed folders for new and edited files.

Watches the configured DOC_INDEXES_ROOT for:
  - New .md/.txt files in */drop/ → index and move to indexed/
  - Modified .md/.txt files in */indexed/ → reindex in place
  - Deleted files in */indexed/ → remove DB records

On startup, processes pending files in drop/ and detects stale files in indexed/
by comparing content hashes. Recovers from incomplete indexing automatically.
"""

import datetime
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import sqlite3
import struct
import threading
import time

import httpx
import numpy as np
from watchfiles import watch, Change

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _read_conf(key, default):
    conf_path = os.path.join(SCRIPT_DIR, "doc-index.conf")
    try:
        with open(conf_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == key:
                        return v.strip()
    except FileNotFoundError:
        pass
    return default


DOC_INDEXES_ROOT = _read_conf("DOC_INDEXES_ROOT", os.path.join(os.path.expanduser("~"), ".openclaw", "workspace", "doc-indexes"))
REGISTRY_PATH = os.path.join(DOC_INDEXES_ROOT, "REGISTRY.md")
OLLAMA_URL = _read_conf("OLLAMA_URL", "http://localhost:11434")
CLAUDE_PROXY_URL = _read_conf("CLAUDE_PROXY_URL", "http://localhost:3456")
EMBED_MODEL = "nomic-embed-text"
MAX_CHUNK_CHARS = 2000  # nomic-embed-text has 8192 token limit; dense code/base64 can be ~1:1 chars/token

# Tagging backends — tried in order. Claude proxy is primary (no Ollama contention),
# Ollama cloud is fallback if proxy is down.
TAG_BACKENDS = [
    {"type": "claude", "model": "claude-sonnet-4-6", "timeout": 30.0},
    {"type": "ollama", "model": "qwen3-coder-next:cloud", "timeout": 180.0},
]
MAX_RETRIES = len(TAG_BACKENDS)
RETRY_BACKOFF = [2, 5]
SIMILARITY_THRESHOLD = 0.75
TRIVIAL_ENTITIES = {"Dan Sasser", "Dan Sasser II", "Gorombo", "Jon", "Jon Pastorizo"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("doc-index-watcher")
logging.getLogger("watchfiles").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

TAG_PROMPT = """Analyze this document section and return a JSON object with these fields:
- content_type: one of "executive_summary", "technical_architecture", "pricing", "timeline", "security", "integration", "compliance", "sales_strategy", "meeting_prep", "questions", "data_architecture", "team_structure", "template", "cv_snippet", "talk_track", "general"
- entities: array of named entities (people, companies, products, technologies, standards)
- price_references: array of price/cost mentions (e.g. "$185,000", "$37,000", "$6,500/mo")
- audience: who this section targets (e.g. "technical decision maker", "sales team", "architect")
- topics: array of 3-5 topic tags (e.g. "HIPAA", "API integration", "Rust security")
- action_items: array of any action items or next steps mentioned

Section heading: {heading}
Document: {filename}

Content:
{content}

Return ONLY valid JSON, no explanation."""

NUMBERED_HEADING = re.compile(r"^(\d+)\.\s+(.+)")
MARKDOWN_HEADING = re.compile(r"^#{1,2}\s+(.+)")
NON_NUMBERED_HEADINGS = [
    "Executive Summary", "The Vision", 'The "Fortress" Engineering Stack',
    "Execution Roadmap", "Investment Schedule", "Your Next Step",
    "Next Steps", "Next Step", "Technical & Integration Questions",
    "Operational & Compliance Questions", "Business & Timeline Questions",
    "Executive Talk Track", "The Hybrid Intelligence Stack",
    "How to Pivot the Answers", "Final Polish for Tuesday",
    "Why This Architecture Prevents Fragmentation",
    "Workload Implications for Phase 0", "How to Pivot",
    "The 15-Minute Discovery Checklist", "Technical Appendix", "Meeting Prep Sheet",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def blob_to_vec(blob):
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def float_list_to_blob(floats):
    return struct.pack(f"{len(floats)}f", *floats)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def file_content_hash(filepath):
    """MD5 hash of file contents for staleness detection."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_str(value):
    """Ensure a tag value is a string — json.dumps lists, pass strings through."""
    if value is None:
        return None
    if isinstance(value, list):
        return json.dumps(value)
    return str(value)


def _ensure_json_array(value):
    """Ensure a tag value is a JSON array string."""
    if value is None:
        return "[]"
    if isinstance(value, list):
        return json.dumps(value)
    if isinstance(value, str):
        return json.dumps([value])
    return "[]"


def _explode_conversations_json(json_path, drop_dir):
    """Convert a ChatGPT conversations JSON export into individual markdown files.

    Each conversation becomes a separate .md file in the same drop/ folder.
    Returns the number of files created.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    if not isinstance(conversations, list):
        log.warning("JSON is not a conversation array: %s", json_path)
        return 0

    created = 0
    for conv in conversations:
        title = conv.get("title") or "Untitled"
        create_time = conv.get("create_time")
        mapping = conv.get("mapping", {})
        model = conv.get("default_model_slug", "unknown")

        # Parse date
        if create_time:
            dt = datetime.datetime.fromtimestamp(create_time, tz=datetime.timezone.utc)
        else:
            dt = datetime.datetime.now(datetime.timezone.utc)
        date_str = dt.strftime("%Y-%m-%d")

        # Walk the message tree in order (follow children from root)
        messages = []
        # Find root node (no parent)
        root_id = None
        for node_id, node in mapping.items():
            if node.get("parent") is None:
                root_id = node_id
                break
        if not root_id:
            continue

        # Traverse the tree depth-first following children
        visit = [root_id]
        while visit:
            node_id = visit.pop(0)
            node = mapping.get(node_id, {})
            msg = node.get("message")
            if msg:
                role = msg.get("author", {}).get("role", "")
                parts = msg.get("content", {}).get("parts", [])
                text_parts = [p for p in parts if isinstance(p, str) and p.strip()]
                if text_parts and role in ("user", "assistant", "system"):
                    text = "\n".join(text_parts)
                    messages.append((role, text))
            # Add children to visit
            children = node.get("children", [])
            visit = children + visit  # prepend for depth-first

        if not messages:
            continue

        # Build markdown
        lines = [
            "---",
            f'title: "{title.replace(chr(34), chr(39))}"',
            f"date: {date_str}",
            f"messages: {len(messages)}",
            f"model: {model}",
            f"source: chatgpt-export",
            "---",
            "",
        ]
        for role, text in messages:
            label = role.capitalize()
            lines.append(f"**{label}:**\n")
            lines.append(text)
            lines.append("")

        # Build safe filename
        title_slug = re.sub(r'[^\w\s-]', '', title)[:50].strip().replace(' ', '_').lower()
        if not title_slug:
            title_slug = "untitled"
        filename = f"{date_str}_{title_slug}.md"

        # Avoid collisions
        dest = os.path.join(drop_dir, filename)
        counter = 1
        while os.path.exists(dest):
            filename = f"{date_str}_{title_slug}_{counter}.md"
            dest = os.path.join(drop_dir, filename)
            counter += 1

        with open(dest, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        created += 1

    return created


def _is_telegram_export(data):
    """Check if a JSON object is a Telegram chat export."""
    return isinstance(data, dict) and "messages" in data and data.get("type") in ("bot_chat", "personal_chat", "private_group", "private_supergroup", "public_group", "public_supergroup")


def _telegram_text_to_str(text):
    """Convert Telegram text field (string or array of mixed objects) to plain string."""
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts = []
        for part in text:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(part.get("text", ""))
        return "".join(parts)
    return ""


def _explode_telegram_json(json_path, drop_dir):
    """Convert a Telegram chat export JSON into daily markdown files.

    Groups messages by date and writes one .md per day.
    Returns the number of files created.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chat_name = data.get("name", "unknown")
    chat_name_slug = re.sub(r'[^\w\s-]', '', chat_name)[:30].strip().replace(' ', '_').lower()
    messages = data.get("messages", [])

    # Group by date
    days = {}
    for msg in messages:
        if msg.get("type") != "message":
            continue
        date_str = msg.get("date", "")[:10]  # "2026-02-19"
        if not date_str:
            continue
        text = _telegram_text_to_str(msg.get("text", ""))
        if not text.strip():
            continue
        sender = msg.get("from", "Unknown")
        time_str = msg.get("date", "")[11:16]  # "00:47"
        if date_str not in days:
            days[date_str] = []
        days[date_str].append((time_str, sender, text))

    created = 0
    for date_str in sorted(days):
        day_msgs = days[date_str]
        lines = [
            "---",
            f'title: "{chat_name} — {date_str}"',
            f"date: {date_str}",
            f"messages: {len(day_msgs)}",
            f"source: telegram-export",
            f"chat: {chat_name}",
            "---",
            "",
        ]
        for time_str, sender, text in day_msgs:
            lines.append(f"**{sender}** [{time_str}]:\n")
            lines.append(text)
            lines.append("")

        filename = f"{date_str}_{chat_name_slug}_telegram.md"
        dest = os.path.join(drop_dir, filename)
        counter = 1
        while os.path.exists(dest):
            filename = f"{date_str}_{chat_name_slug}_telegram_{counter}.md"
            dest = os.path.join(drop_dir, filename)
            counter += 1

        with open(dest, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        created += 1
        log.info("  Created %s (%d messages)", filename, len(day_msgs))

    return created


def _get_chunk_count(db_path):
    """Get total chunk count from a database."""
    try:
        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0


def _get_meta(db_path):
    """Load meta.json for a database directory."""
    meta_path = os.path.join(os.path.dirname(db_path), "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return {}


def update_registry(db_name, db_path):
    """Update REGISTRY.md — add new database or update chunk count.

    For new databases: adds rows to Active Databases, Retention Classifications,
    Next Review Dates tables, and appends to the changelog.
    For existing databases: updates chunk count silently.
    """
    if not os.path.isfile(REGISTRY_PATH):
        log.warning("REGISTRY.md not found, skipping registry update")
        return

    with open(REGISTRY_PATH, "r") as f:
        lines = f.read().split("\n")

    chunk_count = _get_chunk_count(db_path)
    today = datetime.date.today().isoformat()

    # --- Find the database in the Active Databases table ---
    db_row_pattern = re.compile(r"^\|\s*" + re.escape(db_name) + r"\s*\|")
    found_idx = None
    active_table_last_row = None
    in_active_table = False
    past_header = False

    for i, line in enumerate(lines):
        if "## Active Databases" in line:
            in_active_table = True
            continue
        if in_active_table:
            if line.startswith("| Name "):
                past_header = True
                continue
            if line.startswith("|---"):
                continue
            if past_header and line.startswith("|"):
                active_table_last_row = i
                if db_row_pattern.match(line):
                    found_idx = i
                continue
            if past_header and not line.startswith("|"):
                in_active_table = False

    if found_idx is not None:
        # --- Existing database: update chunk count ---
        cols = lines[found_idx].split("|")
        # | Name | Desc | Owner | Created | Retention | Access | Status | Chunks |
        # cols: ['', ' Name ', ..., ' Chunks ', '']
        old_count = cols[-2].strip()
        if old_count == str(chunk_count):
            return  # No change needed
        cols[-2] = f" {chunk_count} "
        lines[found_idx] = "|".join(cols)
        log.info("  Registry: %s chunks %s → %d", db_name, old_count, chunk_count)

    elif active_table_last_row is not None:
        # --- New database: add to all tables ---
        meta = _get_meta(db_path)
        description = meta.get("description", "")
        created = meta.get("created", today)
        if "T" in created:
            created = created.split("T")[0]

        # Active Databases table
        new_row = (f"| {db_name} | {description} | unset | {created} "
                   f"| unset | internal | active | {chunk_count} |")
        lines.insert(active_table_last_row + 1, new_row)

        # Retention Classifications table
        for i in range(len(lines)):
            if lines[i].startswith("| Database ") and "Classification" in lines[i]:
                j = i + 2
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                lines.insert(j, f"| {db_name} | unset | Auto-registered by watcher |")
                break

        # Next Review Dates table
        review_date = (datetime.date.today() + datetime.timedelta(days=90)).isoformat()
        for i in range(len(lines)):
            if lines[i].startswith("| Database ") and "Review Type" in lines[i]:
                j = i + 2
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                lines.insert(j, f"| {db_name} | Quarterly active review | {review_date} |")
                break

        # Actions & Changes Log
        for i in range(len(lines)):
            if lines[i].startswith("| Date ") and "Action" in lines[i] and "Database" in lines[i]:
                j = i + 2
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                detail = (f"Auto-registered — {description}"
                          if description else "Auto-registered by watcher")
                lines.insert(j, f"| {today} | auto-registered | {db_name} | {detail} | watcher |")
                break

        log.info("  Registry: auto-registered %s (%d chunks)", db_name, chunk_count)

    else:
        log.warning("  Registry: could not find Active Databases table")
        return

    # Update "Last updated" date
    for i, line in enumerate(lines):
        if line.startswith("_Last updated:"):
            lines[i] = f"_Last updated: {today}_"
            break

    with open(REGISTRY_PATH, "w") as f:
        f.write("\n".join(lines))



# ---------------------------------------------------------------------------
# Schema migration
# ---------------------------------------------------------------------------

def _migrate_schema(db_path):
    """Add content_hash column to documents table if missing."""
    conn = sqlite3.connect(db_path)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()]
    if "content_hash" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        conn.commit()
        log.info("  Migrated %s: added content_hash column", os.path.basename(os.path.dirname(db_path)))
    conn.close()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def _split_oversized_chunks(chunks):
    """Split chunks that exceed MAX_CHUNK_CHARS into smaller pieces.

    Splits on paragraph boundaries (blank lines) first, then on single
    newlines, then hard-splits as a last resort.
    """
    result = []
    for chunk in chunks:
        if len(chunk["content"]) <= MAX_CHUNK_CHARS:
            result.append(chunk)
            continue

        # Try splitting on paragraph boundaries (double newline)
        paragraphs = re.split(r"\n\s*\n", chunk["content"])
        sub_chunks = []
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) + 2 > MAX_CHUNK_CHARS:
                sub_chunks.append(current.strip())
                current = para
            else:
                current = current + "\n\n" + para if current else para
        if current.strip():
            sub_chunks.append(current.strip())

        # If any sub-chunk is still too large, split on single newlines
        final_subs = []
        for sc in sub_chunks:
            if len(sc) <= MAX_CHUNK_CHARS:
                final_subs.append(sc)
                continue
            lines = sc.split("\n")
            current = ""
            for line in lines:
                if current and len(current) + len(line) + 1 > MAX_CHUNK_CHARS:
                    final_subs.append(current.strip())
                    current = line
                else:
                    current = current + "\n" + line if current else line
            if current.strip():
                final_subs.append(current.strip())

        # Last resort: hard-split any remaining oversized pieces
        truly_final = []
        for sc in final_subs:
            while len(sc) > MAX_CHUNK_CHARS:
                truly_final.append(sc[:MAX_CHUNK_CHARS])
                sc = sc[MAX_CHUNK_CHARS:]
            if sc.strip():
                truly_final.append(sc.strip())

        # Build chunk dicts — first piece keeps original heading, rest get " (cont.)"
        for i, content in enumerate(truly_final):
            heading = chunk["heading"] if i == 0 else f"{chunk['heading']} (cont.)"
            result.append({
                "heading": heading,
                "content": content,
                "line_start": chunk["line_start"],
                "line_end": chunk["line_end"],
            })

    return result


def chunk_document(filepath):
    with open(filepath, "r") as f:
        lines = [l.rstrip("\n") for l in f.readlines()]
    if not lines:
        return []

    # Skip YAML frontmatter (--- ... ---)
    content_start = 0
    if lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                content_start = i + 1
                break

    heading_positions = []
    for i, line in enumerate(lines):
        if i < content_start:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        m = NUMBERED_HEADING.match(stripped)
        if m:
            heading_positions.append((i, stripped))
            continue
        if MARKDOWN_HEADING.match(stripped):
            heading_positions.append((i, stripped.lstrip("#").strip()))
            continue
        for h in NON_NUMBERED_HEADINGS:
            if stripped.startswith(h):
                heading_positions.append((i, stripped))
                break

    if not heading_positions:
        title = lines[0].strip() if lines else os.path.basename(filepath)
        return _split_oversized_chunks([{"heading": title, "content": "\n".join(lines).strip(),
                 "line_start": 1, "line_end": len(lines)}])

    chunks = []
    first_heading_line = heading_positions[0][0]
    if first_heading_line > content_start:
        pre_content = "\n".join(lines[content_start:first_heading_line]).strip()
        if pre_content:
            first_line = next((l.strip() for l in lines[content_start:first_heading_line] if l.strip()), "Introduction")
            chunks.append({"heading": first_line, "content": pre_content,
                           "line_start": content_start + 1, "line_end": first_heading_line})

    for idx, (line_idx, heading) in enumerate(heading_positions):
        end_idx = heading_positions[idx + 1][0] if idx + 1 < len(heading_positions) else len(lines)
        content = "\n".join(lines[line_idx:end_idx]).strip()
        if content:
            chunks.append({"heading": heading, "content": content,
                           "line_start": line_idx + 1, "line_end": end_idx})
    return _split_oversized_chunks(chunks)


# ---------------------------------------------------------------------------
# Tagging
# ---------------------------------------------------------------------------

def _call_claude(client, prompt, backend):
    """Tag via Claude Max Proxy (OpenAI-compatible)."""
    resp = client.post(f"{CLAUDE_PROXY_URL}/v1/chat/completions", json={
        "model": backend["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 500,
    }, timeout=backend["timeout"])
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_ollama(client, prompt, backend):
    """Tag via Ollama API."""
    resp = client.post(f"{OLLAMA_URL}/api/generate", json={
        "model": backend["model"], "prompt": prompt, "format": "json",
        "stream": False, "think": False, "options": {"temperature": 0.1},
    }, timeout=backend["timeout"])
    resp.raise_for_status()
    data = resp.json()
    raw = data.get("response", "").strip()
    if not raw:
        raw = data.get("thinking", "").strip()
    return raw


def _parse_json_response(raw):
    """Parse JSON from a response, stripping markdown fences if present."""
    if not raw:
        raise ValueError("empty response")
    if raw.startswith("```"):
        raw = re.sub(r"^```\w*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        raw = raw.strip()
    return json.loads(raw)


def tag_chunk(client, filename, heading, content):
    prompt = TAG_PROMPT.format(heading=heading, filename=filename, content=content)
    for attempt, backend in enumerate(TAG_BACKENDS):
        try:
            if backend["type"] == "claude":
                raw = _call_claude(client, prompt, backend)
            else:
                raw = _call_ollama(client, prompt, backend)
            return _parse_json_response(raw)
        except Exception as e:
            log.warning("  tag attempt %d/%d (%s/%s): %s",
                        attempt + 1, len(TAG_BACKENDS), backend["type"], backend["model"], e)
            if attempt < len(TAG_BACKENDS) - 1:
                time.sleep(RETRY_BACKOFF[attempt])
    return {}


# ---------------------------------------------------------------------------
# Cross-references
# ---------------------------------------------------------------------------

def compute_xrefs_for_doc(conn, doc_id):
    new_chunks = conn.execute(
        "SELECT chunk_id, entities, topics, price_refs, embedding FROM chunks WHERE doc_id = ?",
        (doc_id,),
    ).fetchall()
    other_chunks = conn.execute(
        "SELECT chunk_id, doc_id, entities, topics, price_refs, embedding FROM chunks WHERE doc_id != ?",
        (doc_id,),
    ).fetchall()

    def _safe_set(raw_json):
        """Parse a JSON array into a set, coercing any non-string items to strings."""
        if not raw_json:
            return set()
        items = json.loads(raw_json)
        if not isinstance(items, list):
            return set()
        return {str(item) if not isinstance(item, str) else item for item in items}

    def parse_row(r, has_doc_id=False):
        offset = 1 if has_doc_id else 0
        return {
            "chunk_id": r[0],
            "entities": _safe_set(r[1 + offset]),
            "topics": _safe_set(r[2 + offset]),
            "prices": _safe_set(r[3 + offset]),
            "embedding": blob_to_vec(r[4 + offset]) if r[4 + offset] else None,
        }

    xrefs = []
    for nr in new_chunks:
        a = parse_row(nr)
        for orr in other_chunks:
            b = parse_row(orr, has_doc_id=True)
            if a["embedding"] is not None and b["embedding"] is not None:
                sim = cosine(a["embedding"], b["embedding"])
                if sim >= SIMILARITY_THRESHOLD:
                    xrefs.append((a["chunk_id"], b["chunk_id"], "similar_content", sim, f"cosine={sim:.3f}"))
            meaningful = (a["entities"] & b["entities"]) - TRIVIAL_ENTITIES
            if len(meaningful) >= 2:
                xrefs.append((a["chunk_id"], b["chunk_id"], "same_entity", None, ", ".join(sorted(meaningful))))
            shared_topics = a["topics"] & b["topics"]
            if len(shared_topics) >= 3:
                xrefs.append((a["chunk_id"], b["chunk_id"], "same_topic", None, ", ".join(sorted(shared_topics))))
            shared_prices = a["prices"] & b["prices"]
            if shared_prices:
                xrefs.append((a["chunk_id"], b["chunk_id"], "price_reference", None, ", ".join(sorted(shared_prices))))
    return xrefs


# ---------------------------------------------------------------------------
# Index a single file
# ---------------------------------------------------------------------------

def _is_indexing_complete(conn, doc_id):
    """Check if a document's indexing completed (all chunks have embeddings)."""
    total = conn.execute("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()[0]
    if total == 0:
        return False
    embedded = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE doc_id = ? AND embedding IS NOT NULL", (doc_id,)
    ).fetchone()[0]
    return embedded == total


def _cleanup_doc(conn, doc_id):
    """Remove a document and all related records (chunks, xrefs)."""
    chunk_ids = [r[0] for r in conn.execute(
        "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
    ).fetchall()]
    if chunk_ids:
        placeholders = ",".join("?" * len(chunk_ids))
        conn.execute(
            f"DELETE FROM cross_references WHERE source_chunk_id IN ({placeholders}) "
            f"OR target_chunk_id IN ({placeholders})",
            chunk_ids + chunk_ids,
        )
    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
    conn.commit()


def index_file(filepath, db_path, is_reindex=False):
    """Index a .txt/.md file into the given database. Returns True on success.

    If is_reindex=True, the file is already in indexed/ and won't be moved.
    """
    filename = os.path.basename(filepath)
    db_name = os.path.basename(os.path.dirname(db_path))
    content_hash = file_content_hash(filepath)

    if is_reindex:
        log.info("Reindexing %s in %s", filename, db_name)
    else:
        log.info("Indexing %s into %s", filename, db_name)

    # Ensure schema is up to date (handles DBs created by other tools)
    _migrate_schema(db_path)

    conn = sqlite3.connect(db_path)

    # Check if already indexed — verify it completed and content hasn't changed
    existing = conn.execute("SELECT doc_id, content_hash FROM documents WHERE filename = ?", (filename,)).fetchone()
    if existing:
        doc_id, stored_hash = existing
        if _is_indexing_complete(conn, doc_id) and stored_hash == content_hash:
            log.info("  Already indexed (doc_id=%d), content unchanged, skipping", doc_id)
            conn.close()
            return True
        if stored_hash != content_hash:
            log.info("  Content changed (doc_id=%d), cleaning up for reindex", doc_id)
        else:
            log.warning("  Incomplete indexing detected (doc_id=%d), cleaning up", doc_id)
        _cleanup_doc(conn, doc_id)

    # Chunk
    chunks = chunk_document(filepath)
    if not chunks:
        log.warning("  No content found, skipping")
        conn.close()
        return False
    log.info("  %d chunks", len(chunks))

    # Insert document + chunks
    title = os.path.splitext(filename)[0]
    conn.execute(
        "INSERT INTO documents (filename, title, filepath, total_chunks, content_hash) VALUES (?, ?, ?, ?, ?)",
        (filename, title, filepath, len(chunks), content_hash),
    )
    doc_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    chunk_rows = []
    for idx, chunk in enumerate(chunks):
        conn.execute(
            "INSERT INTO chunks (doc_id, chunk_index, heading, content, line_start, line_end) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, idx, chunk["heading"], chunk["content"], chunk["line_start"], chunk["line_end"]),
        )
        chunk_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        chunk_rows.append((chunk_id, chunk["heading"], chunk["content"]))
    conn.commit()

    # Check meta.json for skip_tagging flag
    meta = _get_meta(db_path)
    skip_tagging = meta.get("skip_tagging", False)

    # Tag, embed, and cross-reference — clean up on failure
    client = httpx.Client(timeout=60.0)
    try:
        tagged = 0
        if skip_tagging:
            log.info("  Skipping tagging (meta.json skip_tagging=true)")
        else:
            total = len(chunk_rows)
            for i, (chunk_id, heading, content) in enumerate(chunk_rows):
                if total > 50 and (i + 1) % 50 == 0:
                    log.info("  tagging %d/%d...", i + 1, total)
                tags = tag_chunk(client, filename, heading, content)
                if tags:
                    conn.execute(
                        "UPDATE chunks SET content_type=?, entities=?, price_refs=?, audience=?, "
                        "topics=?, action_items=? WHERE chunk_id=?",
                        (_ensure_str(tags.get("content_type")),
                         _ensure_json_array(tags.get("entities")),
                         _ensure_json_array(tags.get("price_references")),
                         _ensure_str(tags.get("audience")),
                         _ensure_json_array(tags.get("topics")),
                         _ensure_json_array(tags.get("action_items")),
                         chunk_id),
                    )
                    tagged += 1
                time.sleep(0.5)
            conn.commit()
            log.info("  %d/%d tagged", tagged, len(chunk_rows))

        # Embed in batches to avoid oversized requests
        EMBED_BATCH_SIZE = 8
        texts = [content[:MAX_CHUNK_CHARS] for _, _, content in chunk_rows]  # safety truncation
        all_embeddings = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i:i + EMBED_BATCH_SIZE]
            resp = client.post(f"{OLLAMA_URL}/api/embed", json={
                "model": EMBED_MODEL,
                "input": [f"search_document: {t}" for t in batch],
            }, timeout=120.0)
            if resp.status_code == 200:
                all_embeddings.extend(resp.json()["embeddings"])
            else:
                log.warning("  Batch %d failed (%s), retrying items individually", i // EMBED_BATCH_SIZE, resp.status_code)
                for t in batch:
                    single_resp = client.post(f"{OLLAMA_URL}/api/embed", json={
                        "model": EMBED_MODEL,
                        "input": [f"search_document: {t}"],
                    }, timeout=120.0)
                    if single_resp.status_code == 200:
                        all_embeddings.extend(single_resp.json()["embeddings"])
                    else:
                        log.warning("  Chunk too large for embed (%d chars), skipping", len(t))
                        all_embeddings.append([])

        embedded = 0
        for idx, (chunk_id, _, _) in enumerate(chunk_rows):
            if all_embeddings[idx]:
                conn.execute("UPDATE chunks SET embedding = ? WHERE chunk_id = ?",
                             (float_list_to_blob(all_embeddings[idx]), chunk_id))
                embedded += 1
        conn.commit()
        log.info("  %d/%d embedded", embedded, len(chunk_rows))

        # Cross-references (skip if tagging was skipped — no entity data to compare)
        xrefs = []
        if not skip_tagging:
            xrefs = compute_xrefs_for_doc(conn, doc_id)
            for src, tgt, rel, score, evidence in xrefs:
                conn.execute("INSERT OR IGNORE INTO cross_references VALUES (?, ?, ?, ?, ?)",
                             (src, tgt, rel, score, evidence))
            conn.commit()
        log.info("  %d cross-references", len(xrefs))

    except Exception as e:
        log.error("  Indexing failed at tag/embed stage: %s", e)
        log.info("  Cleaning up partial doc_id=%d", doc_id)
        _cleanup_doc(conn, doc_id)
        client.close()
        conn.close()
        return False

    client.close()
    conn.close()
    log.info("  Done: doc_id=%d, %d chunks, %d tagged, %d embedded, %d xrefs",
             doc_id, len(chunk_rows), tagged, embedded, len(xrefs))
    return True


def remove_deleted_file(filename, db_path):
    """Remove DB records for a file that was deleted from indexed/."""
    conn = sqlite3.connect(db_path)
    existing = conn.execute("SELECT doc_id FROM documents WHERE filename = ?", (filename,)).fetchone()
    if existing:
        log.info("File deleted: %s, removing doc_id=%d from %s",
                 filename, existing[0], os.path.basename(os.path.dirname(db_path)))
        _cleanup_doc(conn, existing[0])
    conn.close()


# ---------------------------------------------------------------------------
# Startup scan
# ---------------------------------------------------------------------------

def scan_pending():
    """On startup, process pending drop/ files and detect stale indexed/ files."""
    if not os.path.isdir(DOC_INDEXES_ROOT):
        log.warning("doc-indexes root not found: %s", DOC_INDEXES_ROOT)
        return

    for entry in sorted(os.listdir(DOC_INDEXES_ROOT)):
        db_dir = os.path.join(DOC_INDEXES_ROOT, entry)
        db_path = os.path.join(db_dir, "index.db")
        drop_dir = os.path.join(db_dir, "drop")
        indexed_dir = os.path.join(db_dir, "indexed")

        if not os.path.isfile(db_path) or not os.path.isdir(drop_dir):
            continue

        # Migrate schema if needed (adds content_hash column)
        _migrate_schema(db_path)

        # Explode any JSON conversation files first
        for fname in sorted(os.listdir(drop_dir)):
            if not fname.endswith(".json"):
                continue
            filepath = os.path.join(drop_dir, fname)
            if not os.path.isfile(filepath):
                continue
            try:
                with open(filepath, "r", encoding="utf-8") as jf:
                    raw = json.load(jf)
                if _is_telegram_export(raw):
                    count = _explode_telegram_json(filepath, drop_dir)
                    log.info("Exploded Telegram export %s into %d daily files", fname, count)
                else:
                    count = _explode_conversations_json(filepath, drop_dir)
                    log.info("Exploded %s into %d conversation files", fname, count)
                os.remove(filepath)
            except Exception as e:
                log.error("Failed to explode JSON %s: %s", filepath, e)

        # Process pending files in drop/
        for fname in sorted(os.listdir(drop_dir)):
            if not (fname.endswith(".txt") or fname.endswith(".md")):
                continue
            filepath = os.path.join(drop_dir, fname)
            if not os.path.isfile(filepath):
                continue

            try:
                success = index_file(filepath, db_path)
                if success and os.path.isdir(indexed_dir):
                    dest = os.path.join(indexed_dir, fname)
                    shutil.move(filepath, dest)
                    log.info("  Moved to indexed/")
            except Exception as e:
                log.error("Failed to index %s: %s", filepath, e)

        # Scan indexed/ for stale files (content changed since last index)
        if not os.path.isdir(indexed_dir):
            continue

        conn = sqlite3.connect(db_path)
        for fname in sorted(os.listdir(indexed_dir)):
            if not (fname.endswith(".txt") or fname.endswith(".md")):
                continue
            filepath = os.path.join(indexed_dir, fname)
            if not os.path.isfile(filepath):
                continue

            current_hash = file_content_hash(filepath)
            row = conn.execute("SELECT doc_id, content_hash FROM documents WHERE filename = ?", (fname,)).fetchone()

            if row is None:
                # File in indexed/ but not in DB — index it in place
                log.info("Orphaned file in indexed/: %s, indexing", fname)
                conn.close()
                try:
                    index_file(filepath, db_path, is_reindex=True)
                except Exception as e:
                    log.error("Failed to index orphan %s: %s", filepath, e)
                conn = sqlite3.connect(db_path)
                continue

            doc_id, stored_hash = row
            if stored_hash != current_hash:
                log.info("Stale file detected: %s (hash mismatch)", fname)
                conn.close()
                try:
                    index_file(filepath, db_path, is_reindex=True)
                except Exception as e:
                    log.error("Failed to reindex %s: %s", filepath, e)
                conn = sqlite3.connect(db_path)
                continue

            # Also check for incomplete indexing
            if not _is_indexing_complete(conn, doc_id):
                log.warning("Incomplete indexing for %s, reindexing", fname)
                conn.close()
                try:
                    index_file(filepath, db_path, is_reindex=True)
                except Exception as e:
                    log.error("Failed to reindex %s: %s", filepath, e)
                conn = sqlite3.connect(db_path)

        conn.close()

    # Update registry for all databases (chunk counts + auto-register new ones)
    log.info("Updating registry...")
    for entry in sorted(os.listdir(DOC_INDEXES_ROOT)):
        db_dir = os.path.join(DOC_INDEXES_ROOT, entry)
        db_path = os.path.join(db_dir, "index.db")
        if os.path.isfile(db_path):
            update_registry(entry, db_path)


# ---------------------------------------------------------------------------
# Watch loop
# ---------------------------------------------------------------------------

def is_drop_file(path):
    """Check if a path is a .txt, .md, or .json file inside a */drop/ folder under doc-indexes."""
    if not (path.endswith(".txt") or path.endswith(".md") or path.endswith(".json")):
        return False
    parts = path.split(os.sep)
    try:
        idx = parts.index("doc-indexes")
        return len(parts) >= idx + 4 and parts[idx + 2] == "drop"
    except ValueError:
        return False


def is_indexed_file(path):
    """Check if a path is a .txt or .md file inside a */indexed/ folder under doc-indexes."""
    if not (path.endswith(".txt") or path.endswith(".md")):
        return False
    parts = path.split(os.sep)
    try:
        idx = parts.index("doc-indexes")
        return len(parts) >= idx + 4 and parts[idx + 2] == "indexed"
    except ValueError:
        return False


def get_db_path_for_file(filepath):
    """Given a file in .../doc-indexes/<name>/{drop,indexed}/file, return the index.db path."""
    db_dir = os.path.dirname(os.path.dirname(filepath))
    return os.path.join(db_dir, "index.db")


def _process_event(change_type, path):
    """Process a single file system event."""
    # New file in drop/ → index and move to indexed/
    if change_type == Change.added and is_drop_file(path):
        if not os.path.isfile(path):
            return
        time.sleep(2)  # NFS write settle

        # JSON conversation files → explode into individual markdown files
        if path.endswith(".json"):
            drop_dir = os.path.dirname(path)
            try:
                with open(path, "r", encoding="utf-8") as jf:
                    raw = json.load(jf)
                if _is_telegram_export(raw):
                    count = _explode_telegram_json(path, drop_dir)
                    log.info("Exploded Telegram export %s into %d daily files", os.path.basename(path), count)
                else:
                    count = _explode_conversations_json(path, drop_dir)
                    log.info("Exploded %s into %d conversation files", os.path.basename(path), count)
                os.remove(path)
            except Exception as e:
                log.error("Failed to explode JSON %s: %s", path, e)
            return

        db_path = get_db_path_for_file(path)
        if not os.path.isfile(db_path):
            log.warning("No index.db found for %s, skipping", path)
            return

        try:
            success = index_file(path, db_path)
            if success:
                indexed_dir = os.path.join(os.path.dirname(os.path.dirname(path)), "indexed")
                if os.path.isdir(indexed_dir):
                    dest = os.path.join(indexed_dir, os.path.basename(path))
                    shutil.move(path, dest)
                    log.info("  Moved to indexed/")
                db_name = os.path.basename(os.path.dirname(db_path))
                update_registry(db_name, db_path)
        except Exception as e:
            log.error("Failed to index %s: %s", path, e)

    # Modified file in indexed/ → reindex in place
    # (NFS can report edits as Change.added, so handle both)
    elif change_type in (Change.modified, Change.added) and is_indexed_file(path):
        if not os.path.isfile(path):
            return
        time.sleep(2)  # NFS write settle

        db_path = get_db_path_for_file(path)
        if not os.path.isfile(db_path):
            return

        try:
            success = index_file(path, db_path, is_reindex=True)
            if success:
                db_name = os.path.basename(os.path.dirname(db_path))
                update_registry(db_name, db_path)
        except Exception as e:
            log.error("Failed to reindex %s: %s", path, e)

    # Deleted file in indexed/ → remove DB records
    elif change_type == Change.deleted and is_indexed_file(path):
        db_path = get_db_path_for_file(path)
        if not os.path.isfile(db_path):
            return

        try:
            remove_deleted_file(os.path.basename(path), db_path)
            db_name = os.path.basename(os.path.dirname(db_path))
            update_registry(db_name, db_path)
        except Exception as e:
            log.error("Failed to clean up deleted %s: %s", path, e)


def _worker(event_queue):
    """Worker thread — processes file events sequentially from the queue."""
    while True:
        change_type, path = event_queue.get()
        try:
            _process_event(change_type, path)
        except Exception as e:
            log.error("Unhandled error processing %s: %s", path, e)
        finally:
            event_queue.task_done()


def run_watcher():
    log.info("Starting Document Index File Watcher")
    log.info("Monitoring: %s", DOC_INDEXES_ROOT)

    # Process anything pending from before we started
    scan_pending()

    # Start worker thread for sequential event processing
    event_queue = queue.Queue()
    worker = threading.Thread(target=_worker, args=(event_queue,), daemon=True)
    worker.start()

    log.info("Watching for changes...")
    for changes in watch(DOC_INDEXES_ROOT, recursive=True):
        for change_type, path in changes:
            if is_drop_file(path) or is_indexed_file(path):
                depth = event_queue.qsize()
                log.info("Queued: %s %s%s",
                         change_type.name, os.path.basename(path),
                         f" (queue depth: {depth})" if depth else "")
                event_queue.put((change_type, path))


if __name__ == "__main__":
    run_watcher()
