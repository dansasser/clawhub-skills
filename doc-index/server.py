"""Document Index MCP Server — portable, per-agent edition.

Runs from the agent's workspace dir. All paths relative to cwd.
Config in doc-index.conf next to this script.

Usage:
  cd ~/.openclaw/workspace
  python /path/to/doc-index/server.py
"""

import datetime
import json
import os
import sqlite3
import struct
import time

import httpx
import numpy as np
from fastmcp import FastMCP

import query_router
import query_builder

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
OLLAMA_URL = _read_conf("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = _read_conf("EMBED_MODEL", "nomic-embed-text")

mcp = FastMCP("doc-index")

SCHEMA_SQL = """
CREATE TABLE documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    filepath TEXT NOT NULL,
    total_chunks INTEGER DEFAULT 0,
    content_hash TEXT
);

CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(doc_id),
    chunk_index INTEGER NOT NULL,
    heading TEXT NOT NULL,
    content TEXT NOT NULL,
    line_start INTEGER,
    line_end INTEGER,
    content_type TEXT,
    entities TEXT,
    price_refs TEXT,
    audience TEXT,
    topics TEXT,
    action_items TEXT,
    embedding BLOB,
    UNIQUE(doc_id, chunk_index)
);

CREATE TABLE cross_references (
    source_chunk_id INTEGER NOT NULL REFERENCES chunks(chunk_id),
    target_chunk_id INTEGER NOT NULL REFERENCES chunks(chunk_id),
    relation_type TEXT NOT NULL,
    similarity_score REAL,
    evidence TEXT,
    PRIMARY KEY (source_chunk_id, target_chunk_id, relation_type)
);

CREATE VIEW v_chunks_full AS
SELECT c.chunk_id, d.filename, d.title, c.chunk_index, c.heading,
       c.content, c.content_type, c.entities, c.price_refs,
       c.audience, c.topics, c.action_items
FROM chunks c JOIN documents d ON c.doc_id = d.doc_id;

CREATE VIEW v_by_content_type AS
SELECT content_type, COUNT(*) as chunk_count
FROM chunks WHERE content_type IS NOT NULL
GROUP BY content_type ORDER BY chunk_count DESC;

CREATE VIEW v_entity_index AS
SELECT j.value AS entity, c.chunk_id, d.filename, c.heading
FROM chunks c
JOIN documents d ON c.doc_id = d.doc_id,
json_each(c.entities) j
WHERE c.entities IS NOT NULL AND c.entities != '[]'
ORDER BY j.value;

CREATE VIEW v_price_index AS
SELECT j.value AS price_ref, c.chunk_id, d.filename, c.heading
FROM chunks c
JOIN documents d ON c.doc_id = d.doc_id,
json_each(c.price_refs) j
WHERE c.price_refs IS NOT NULL AND c.price_refs != '[]'
ORDER BY j.value;

CREATE VIEW v_topic_index AS
SELECT j.value AS topic, COUNT(*) as chunk_count,
       GROUP_CONCAT(c.chunk_id) as chunk_ids
FROM chunks c, json_each(c.topics) j
WHERE c.topics IS NOT NULL AND c.topics != '[]'
GROUP BY j.value ORDER BY chunk_count DESC;

CREATE VIEW v_action_items AS
SELECT j.value AS action_item, c.chunk_id, d.filename, c.heading
FROM chunks c
JOIN documents d ON c.doc_id = d.doc_id,
json_each(c.action_items) j
WHERE c.action_items IS NOT NULL AND c.action_items != '[]';

CREATE VIEW v_xref_network AS
SELECT xr.relation_type, xr.similarity_score, xr.evidence,
       sc.chunk_id as src_id, sd.filename as src_file, sc.heading as src_heading,
       tc.chunk_id as tgt_id, td.filename as tgt_file, tc.heading as tgt_heading
FROM cross_references xr
JOIN chunks sc ON xr.source_chunk_id = sc.chunk_id
JOIN documents sd ON sc.doc_id = sd.doc_id
JOIN chunks tc ON xr.target_chunk_id = tc.chunk_id
JOIN documents td ON tc.doc_id = td.doc_id
ORDER BY xr.similarity_score DESC;
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_db(db: str = ""):
    if not db:
        path = os.path.join(DOC_INDEXES_ROOT, "longevity", "index.db")
    elif os.path.isfile(db):
        path = db
    else:
        path = os.path.join(DOC_INDEXES_ROOT, db, "index.db")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Database not found: {path}")
    return sqlite3.connect(path)


def blob_to_vec(blob):
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def embed_query(text):
    with httpx.Client() as client:
        resp = client.post(f"{OLLAMA_URL}/api/embed", json={
            "model": EMBED_MODEL, "input": [f"search_query: {text}"],
        }, timeout=30.0)
        resp.raise_for_status()
        return np.array(resp.json()["embeddings"][0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Query Tools
# ---------------------------------------------------------------------------

def _semantic_search(query: str, n: int, db: str) -> list[dict]:
    qvec = embed_query(query)
    conn = get_db(db)
    results = []
    for chunk_id, heading, blob, filename, content_type in conn.execute(
        "SELECT c.chunk_id, c.heading, c.embedding, d.filename, c.content_type "
        "FROM chunks c JOIN documents d ON c.doc_id = d.doc_id "
        "WHERE c.embedding IS NOT NULL"
    ):
        sim = cosine(qvec, blob_to_vec(blob))
        results.append({
            "score": round(sim, 3), "chunk_id": chunk_id,
            "heading": heading, "filename": filename.replace(".txt", "").replace(".md", ""),
            "content_type": content_type,
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    conn.close()
    return results[:n]


def _relational_search(query: str, intent: dict, db_name: str, n: int) -> dict:
    relations_db = os.path.join(DOC_INDEXES_ROOT, db_name, "relations.db")
    if not os.path.isfile(relations_db):
        return {"error": "No relations.db for this database"}

    intent_type = intent.get("type", "semantic")
    entities = intent.get("entities", [])
    time_range = intent.get("time_range")

    if intent_type == "action":
        sql, params = query_builder.build_action_items_query(
            entities=entities or None, time_range=time_range, limit=n)
    elif intent_type == "relationship":
        entity = entities[0] if entities else query
        sql, params = query_builder.build_relationship_query(
            entity=entity, time_range=time_range, limit=n)
    elif intent_type == "entity_lookup":
        sql, params = query_builder.build_entity_lookup(
            entities=entities, time_range=time_range, limit=n)
    elif intent_type == "structured":
        sql, params = query_builder.build_session_query(
            time_range=time_range, limit=n)
    else:
        sql, params = query_builder.build_entity_lookup(
            entities=entities, time_range=time_range, limit=n)

    rows = query_builder.execute_relational(relations_db, sql, params)
    return {"results": rows, "intent": intent}


@mcp.tool()
def search(query: str, n: int = 10, db: str = "", mode: str = "auto",
           time_range: str = "", entities: str = "", content_types: str = "") -> dict:
    """Search across indexed chunks. Supports semantic, relational, and hybrid modes.

    Args:
        query: Natural language search query.
        n: Number of results to return (default 10).
        db: Database name or path. Leave empty for default.
        mode: Query mode — "auto" (default), "semantic", or "relational".
        time_range: Optional time filter — "last_7_days", "last_30_days", or date range.
        entities: Optional comma-separated entity names to filter by.
        content_types: Optional comma-separated content types to filter by.
    """
    t0 = time.time()

    if not db:
        db_name = "longevity"
    elif os.path.isfile(db):
        db_name = os.path.basename(os.path.dirname(db))
    else:
        db_name = db

    relations_db = os.path.join(DOC_INDEXES_ROOT, db_name, "relations.db")
    has_relations = os.path.isfile(relations_db)

    if mode == "semantic" or not has_relations:
        results = _semantic_search(query, n, db)
        return {"mode": "semantic", "results": results, "count": len(results),
                "execution_time_ms": int((time.time() - t0) * 1000)}

    if mode == "relational":
        intent = query_router.classify_intent(query, relations_db)
        intent["type"] = intent.get("type", "structured")
        rel = _relational_search(query, intent, db_name, n)
        return {"mode": "relational", **rel, "count": len(rel.get("results", [])),
                "execution_time_ms": int((time.time() - t0) * 1000)}

    intent = query_router.classify_intent(query, relations_db)

    if entities:
        intent["entities"] = [e.strip() for e in entities.split(",")]
    if time_range:
        intent["time_range"] = query_router.parse_time_range(time_range)
    if content_types:
        intent["content_types"] = [c.strip() for c in content_types.split(",")]

    intent_type = intent.get("type", "semantic")

    if intent_type == "semantic":
        results = _semantic_search(query, n, db)
        return {"mode": "semantic", "results": results, "count": len(results),
                "execution_time_ms": int((time.time() - t0) * 1000)}
    elif intent_type == "hybrid":
        sem = _semantic_search(query, n, db)
        rel = _relational_search(query, intent, db_name, n)
        merged = query_builder.merge_results(sem, rel.get("results", {}), limit=n)
        return {"mode": "hybrid", "intent": intent, **merged,
                "execution_time_ms": int((time.time() - t0) * 1000)}
    else:
        rel = _relational_search(query, intent, db_name, n)
        return {"mode": "relational", **rel, "count": len(rel.get("results", [])),
                "execution_time_ms": int((time.time() - t0) * 1000)}


@mcp.tool()
def get_chunk(chunk_id: int, db: str = "") -> dict:
    """Get full content and metadata for a specific chunk by its ID.

    Args:
        chunk_id: The numeric chunk ID (from search results or list_chunks).
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    row = conn.execute(
        "SELECT chunk_id, filename, heading, content, content_type, "
        "entities, price_refs, audience, topics, action_items "
        "FROM v_chunks_full WHERE chunk_id = ?", (chunk_id,)
    ).fetchone()
    if not row:
        return {"error": f"Chunk {chunk_id} not found"}
    return {
        "chunk_id": row[0], "filename": row[1].replace(".txt", "").replace(".md", ""),
        "heading": row[2], "content": row[3], "content_type": row[4],
        "entities": json.loads(row[5]) if row[5] else [],
        "price_refs": json.loads(row[6]) if row[6] else [],
        "audience": row[7],
        "topics": json.loads(row[8]) if row[8] else [],
        "action_items": json.loads(row[9]) if row[9] else [],
    }


@mcp.tool()
def list_chunks(content_type: str = "", db: str = "") -> list[dict]:
    """List all chunks in the index, optionally filtered by content type.

    Args:
        content_type: Optional filter. Leave empty for all.
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    if content_type:
        rows = conn.execute(
            "SELECT chunk_id, filename, heading, content_type FROM v_chunks_full WHERE content_type = ?",
            (content_type,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT chunk_id, filename, heading, content_type FROM v_chunks_full").fetchall()
    return [{"chunk_id": r[0], "filename": r[1].replace(".txt", "").replace(".md", ""), "heading": r[2], "content_type": r[3]} for r in rows]


@mcp.tool()
def list_docs(db: str = "") -> list[dict]:
    """List all indexed documents with their chunk counts.

    Args:
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute("SELECT doc_id, filename, total_chunks FROM documents").fetchall()
    return [{"doc_id": r[0], "filename": r[1].replace(".txt", "").replace(".md", ""), "chunks": r[2]} for r in rows]


@mcp.tool()
def find_entity(name: str, db: str = "") -> list[dict]:
    """Find all chunks that mention a specific entity.

    Args:
        name: Entity name to search for (case-insensitive substring match).
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute(
        "SELECT chunk_id, filename, heading FROM v_entity_index WHERE entity = ?", (name,)).fetchall()
    if not rows:
        rows = conn.execute(
            "SELECT chunk_id, filename, heading FROM v_entity_index WHERE entity LIKE ?",
            (f"%{name}%",)).fetchall()
    return [{"chunk_id": r[0], "filename": r[1].replace(".txt", "").replace(".md", ""), "heading": r[2]} for r in rows]


@mcp.tool()
def list_entities(n: int = 20, db: str = "") -> list[dict]:
    """List all entities ranked by how many chunks mention them.

    Args:
        n: Number of entities to return (default 20).
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute(
        "SELECT entity, COUNT(*) as cnt FROM v_entity_index GROUP BY entity ORDER BY cnt DESC LIMIT ?", (n,)).fetchall()
    return [{"entity": r[0], "chunk_count": r[1]} for r in rows]


@mcp.tool()
def list_prices(db: str = "") -> list[dict]:
    """List all price references found across documents with their source chunks.

    Args:
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute(
        "SELECT price_ref, COUNT(*) as cnt, GROUP_CONCAT(DISTINCT filename) "
        "FROM v_price_index GROUP BY price_ref ORDER BY cnt DESC").fetchall()
    return [{"price": r[0], "chunk_count": r[1], "documents": r[2].replace(".txt", "").replace(".md", "")} for r in rows]


@mcp.tool()
def list_actions(db: str = "") -> list[dict]:
    """List all action items extracted from the documents.

    Args:
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute("SELECT action_item, filename, heading FROM v_action_items").fetchall()
    return [{"action": r[0], "filename": r[1].replace(".txt", "").replace(".md", ""), "heading": r[2]} for r in rows]


@mcp.tool()
def list_topics(n: int = 20, db: str = "") -> list[dict]:
    """List topic tags ranked by how many chunks they appear in.

    Args:
        n: Number of topics to return (default 20).
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute("SELECT topic, chunk_count FROM v_topic_index LIMIT ?", (n,)).fetchall()
    return [{"topic": r[0], "chunk_count": r[1]} for r in rows]


@mcp.tool()
def list_types(db: str = "") -> list[dict]:
    """List content type distribution across all chunks.

    Args:
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    rows = conn.execute("SELECT * FROM v_by_content_type").fetchall()
    return [{"content_type": r[0], "chunk_count": r[1]} for r in rows]


@mcp.tool()
def find_xrefs(relation_type: str = "", n: int = 20, db: str = "") -> list[dict]:
    """Find cross-references between chunks from different documents.

    Args:
        relation_type: Optional filter — "similar_content", "same_entity", "same_topic", or "price_reference".
        n: Number of results (default 20).
        db: Path to SQLite database. Leave empty for default.
    """
    conn = get_db(db)
    if relation_type:
        rows = conn.execute(
            "SELECT relation_type, similarity_score, evidence, src_id, src_file, src_heading, "
            "tgt_id, tgt_file, tgt_heading FROM v_xref_network "
            "WHERE relation_type = ? ORDER BY COALESCE(similarity_score, 0) DESC LIMIT ?",
            (relation_type, n)).fetchall()
    else:
        rows = conn.execute(
            "SELECT relation_type, similarity_score, evidence, src_id, src_file, src_heading, "
            "tgt_id, tgt_file, tgt_heading FROM v_xref_network "
            "ORDER BY COALESCE(similarity_score, 0) DESC LIMIT ?", (n,)).fetchall()
    return [{
        "relation": r[0], "score": r[1], "evidence": r[2],
        "source": {"chunk_id": r[3], "filename": r[4].replace(".txt", "").replace(".md", ""), "heading": r[5]},
        "target": {"chunk_id": r[6], "filename": r[7].replace(".txt", "").replace(".md", ""), "heading": r[8]},
    } for r in rows]


@mcp.tool()
def run_sql(query: str, db: str = "") -> list[dict]:
    """Run a read-only SQL query against the index database. Only SELECT statements allowed.

    Args:
        query: SQL query (must be a SELECT statement).
        db: Path to SQLite database. Leave empty for default.
    """
    stripped = query.strip().upper()
    if not stripped.startswith("SELECT"):
        return [{"error": "Only SELECT queries are allowed"}]
    conn = get_db(db)
    try:
        cursor = conn.execute(query)
        cols = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        return [dict(zip(cols, row)) for row in rows]
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def list_databases() -> list[dict]:
    """List all available document index databases."""
    if not os.path.isdir(DOC_INDEXES_ROOT):
        return [{"error": "No doc-indexes directory found"}]
    results = []
    for entry in sorted(os.listdir(DOC_INDEXES_ROOT)):
        db_dir = os.path.join(DOC_INDEXES_ROOT, entry)
        db_path = os.path.join(db_dir, "index.db")
        if not os.path.isdir(db_dir) or not os.path.isfile(db_path):
            continue
        meta = {}
        meta_path = os.path.join(db_dir, "meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        try:
            conn = sqlite3.connect(db_path)
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            conn.close()
        except Exception:
            doc_count = chunk_count = 0
        results.append({
            "name": meta.get("name", entry),
            "db_path": db_path,
            "documents": doc_count,
            "chunks": chunk_count,
            "created": meta.get("created", ""),
            "description": meta.get("description", ""),
        })
    return results


@mcp.tool()
def create_database(name: str, description: str = "") -> dict:
    """Create a new document index database with a drop folder for auto-indexing.

    Args:
        name: Name for the database (e.g. "my-project"). Used as folder name.
        description: Optional description of what this database contains.
    """
    db_dir = os.path.join(DOC_INDEXES_ROOT, name)
    if os.path.exists(db_dir):
        return {"error": f"Database '{name}' already exists"}

    os.makedirs(os.path.join(db_dir, "drop"), exist_ok=True)
    os.makedirs(os.path.join(db_dir, "indexed"), exist_ok=True)

    db_path = os.path.join(db_dir, "index.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.close()

    meta = {
        "name": name,
        "created": datetime.datetime.now().isoformat(),
        "description": description,
    }
    with open(os.path.join(db_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    return {
        "name": name,
        "db_path": db_path,
        "drop_folder": os.path.join(db_dir, "drop"),
        "description": description,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
