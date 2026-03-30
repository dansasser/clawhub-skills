#!/usr/bin/env python3
"""
RAG Orchestrator — Main Agent for Enterprise RAG-First Search

Searches all indexed databases in priority-tiered batches, reasons about gaps,
queries GitHub and Context7 for code/library content, prepares web search queries,
and handles Protocol Agent authorization handoff.

Usage:
    python3 rag_orchestrator.py "<search query>"
"""

import json
import re
import subprocess
import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add script dir to path for models import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import SearchChunk, parse_search_results, EpistemicClass, SensitivityFlag
from search_scoring import SearchScorer, SearchResult
from typing import Dict, List, Optional, Tuple
import requests
from datetime import datetime

# === Configuration ===

MAX_CONCURRENT_SEARCHES = 5
MAX_RETRY_ATTEMPTS = 5

# Priority tiers for database search
TIER_0 = ["saved-memories", "tasks", "archive", "protocols"]   # Verified knowledge
TIER_C = ["chat-sessions", "chat-history"]                      # Conversational — reasoning gate
TIER_2 = ["longevity", "clients", "contacts", "leads", "personas"]
TIER_3 = ["tools", "governance-design", "bugs", "model-1",
          "database-education", "demo-personas", "team-members", "vendors",
          "ChatGPT", "consultations", "dlp-audit", "projects", "prompts", "tutorials"]

# Base path for doc-index databases
DOC_INDEX_BASE = "/home/ollie/openclaw-data/workspace/doc-indexes"

# Claude Sonnet endpoint for query rework
CLAUDE_PROXY_URL = "http://192.168.0.131:3456/v1/chat/completions"
CLAUDE_MODEL = "claude-sonnet-4-6"

# Confidence thresholds for gap analysis
STRONG_THRESHOLD = 0.75
MODERATE_THRESHOLD = 0.60

# Local intent patterns — queries about personal/local data that web can't help with
LOCAL_INTENT_PATTERNS = [
    r'\bmy\b', r'\bour\b', r'\bwe\b', r'\bdan\b',
    r'\btask', r'\btodo\b', r'\bcontact', r'\bclient',
    r'\bpersona', r'\bcalendar\b', r'\bschedule\b',
    r'\bwhat did (we|i|dan)\b', r'\bwho did (we|i)\b',
    r'\bwhat are (my|our)\b', r'\bwhat\'s (my|our)\b',
    r'\blast (meeting|call|session|conversation)\b',
    r'\baction item', r'\bdecision\b.*\bmade\b',
    r'\bremember when\b', r'\bwhat happened\b',
]

def is_local_intent(query: str) -> bool:
    """Check if a query is about local/personal data where web search is useless."""
    q = query.lower()
    return any(re.search(pat, q) for pat in LOCAL_INTENT_PATTERNS)

# Ollama endpoint for reasoning gate (free, local)
OLLAMA_URL = "http://192.168.0.131:11434/v1/chat/completions"
OLLAMA_MODEL = "qwen3.5:397b-cloud"

# Reasoning gate config
REASONING_GATE_THRESHOLD = 0.60   # Only classify chunks scoring above this
REASONING_GATE_MAX_CHUNKS = 10    # Max chunks to send to LLM (cost control)
REASONING_GATE_TIMEOUT = 10       # Seconds

# Epistemic classification weights
EPISTEMIC_WEIGHTS = {
    "factual": 1.0,
    "research": 1.0,
    "decision": 0.8,
    "procedural": 0.7,
    "conversational": 0.0,
    "echo": 0.0,
}

# Query classification signals
GITHUB_SIGNALS = [
    "github", "repo", "repository", "release", "changelog", "version",
    "update", "upgrade", "commit", "pull request", "merge", "branch",
    "issue", "bug report", "source code", "open source", "npm", "pypi",
    "pip install", "crate", "gem", "nuget", "maven", "gradle",
    "star", "fork", "contributor", "license"
]

CONTEXT7_SIGNALS = [
    "documentation", "docs", "api", "library", "framework", "sdk",
    "how to", "example", "tutorial", "reference", "guide",
    "migration", "breaking change", "deprecat", "install",
    "setup", "config", "import", "require", "usage"
]

# Complexity classification patterns
SIMPLE_PATTERNS = [
    r"^what(?:'s| is) [\w']+(?:'s)? (?:email|phone|address|name|number)\b",
    r"^who is \w+",
    r"^what(?:'s| is) (?:the )?(?:ip|port|url|path|password|key)\b",
]

COUNT_PATTERNS = [
    r"\b(?:five|four|three|six|seven|eight|nine|ten|\d+)\s+\w+",
    r"\bhow many\b", r"\ball\b.*\blist\b", r"\bevery\b", r"\bcomplete list\b",
    r"\bfull list\b", r"\blist all\b", r"\bwhat are the\b",
]

ANALYSIS_PATTERNS = [
    r"\bcompare\b", r"\banalyze\b", r"\banalysis\b", r"\bcomprehensive\b",
    r"\breview\b.*\b(?:all|entire|full)\b", r"\bin depth\b", r"\bdeep dive\b",
]

# === Helper Functions ===

def log(msg: str, level: str = "INFO"):
    """Print timestamped log message."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}")


def classify_query(query: str) -> Dict:
    """
    VVP — Validate, classify, and route a search query.

    Returns complexity (simple/standard/deep), threshold level,
    whether to skip the Critic stage, and full source routing.

    Replaces the old classify_query that only returned {github, context7}.
    The old keys are still present for backward compatibility.
    """
    query_lower = query.lower()

    # --- Source routing ---
    needs_github = any(s in query_lower for s in GITHUB_SIGNALS)
    needs_context7 = any(s in query_lower for s in CONTEXT7_SIGNALS)
    # Version patterns suggest release/package queries
    if re.search(r'v?\d+\.\d+(\.\d+)?', query):
        needs_github = True
        needs_context7 = True

    # --- Complexity classification (rule-based, no LLM) ---
    is_simple = any(re.search(p, query_lower) for p in SIMPLE_PATTERNS)
    is_count = any(re.search(p, query_lower) for p in COUNT_PATTERNS)
    is_analysis = any(re.search(p, query_lower) for p in ANALYSIS_PATTERNS)
    is_local = is_local_intent(query)

    if is_simple and not is_count and not is_analysis:
        complexity = "simple"
    elif is_analysis:
        complexity = "deep"
    else:
        complexity = "standard"

    # --- Threshold level ---
    if complexity == "deep":
        threshold_level = "strict"
    else:
        threshold_level = "moderate"

    # --- Skip Critic for simple lookups ---
    skip_critic = (complexity == "simple")

    result = {
        # New VVP fields
        "complexity": complexity,
        "threshold_level": threshold_level,
        "skip_critic": skip_critic,
        "sources": {
            "doc_index": True,
            "github": needs_github,
            "context7": needs_context7,
            "web": False,  # only on Critic fail or --force-web
        },
        # Backward compatibility
        "github": needs_github,
        "context7": needs_context7,
    }

    log(f"VVP: complexity={complexity}, threshold={threshold_level}, "
        f"skip_critic={skip_critic}, "
        f"sources=[doc_index"
        f"{', github' if needs_github else ''}"
        f"{', context7' if needs_context7 else ''}"
        f"]", "VVP")

    return result


def expand_query(query: str, classification: Dict) -> Dict:
    """
    Ideator stage — expand a query into multiple search variations.

    Uses Claude Sonnet to generate 3-5 alternative queries + extract key entities
    + detect expected item count. Skipped for simple queries.

    Returns: { "queries": [...], "entities": [...], "expected_count": int|None,
               "expected_items": [...] }
    """
    if classification.get("skip_critic"):
        # Simple queries don't need expansion
        return {
            "queries": [query],
            "entities": [],
            "expected_count": None,
            "expected_items": None,
        }

    log("Ideator: expanding query", "IDEATOR")

    prompt = f"""Given this search query: "{query}"

Generate 3-5 alternative search queries that would find the same information from different angles. Include:
- A rephrased version using different words
- A version using specific entity names or technical terms if identifiable
- A version using broader context
- A version targeting the specific answer type (if the query asks for a list, include likely list items)

Also extract key entities (proper nouns only — names, frameworks, products, not generic words).

Also detect: if the query asks for a specific count of items (e.g., "five agents", "three laws"), what is the expected count?

Return ONLY valid JSON, no markdown fences:
{{"queries": ["...", "..."], "entities": ["..."], "expected_count": null, "expected_items": null}}

For expected_items: if you know the specific item names being asked about, list them. Otherwise null."""

    try:
        resp = requests.post(
            CLAUDE_PROXY_URL,
            json={
                "model": CLAUDE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 500,
                "temperature": 0.3,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"].strip()
            # Strip markdown fences if present
            if content.startswith("```"):
                content = re.sub(r"^```\w*\n?", "", content)
                content = re.sub(r"\n?```$", "", content)
                content = content.strip()
            result = json.loads(content)
            # Always include the original query
            if query not in result.get("queries", []):
                result["queries"].insert(0, query)
            log(f"Ideator: {len(result.get('queries', []))} queries, "
                f"{len(result.get('entities', []))} entities, "
                f"expected_count={result.get('expected_count')}", "IDEATOR")
            return result
        else:
            log(f"Ideator LLM call failed ({resp.status_code}), using original query", "WARN")
    except Exception as e:
        log(f"Ideator error: {e}, using original query", "WARN")

    # Fallback: original query only
    return {
        "queries": [query],
        "entities": [],
        "expected_count": None,
        "expected_items": None,
    }


def extract_library_name(query: str) -> str:
    """
    Extract the most likely library/package name from a query for Context7.
    Strips version numbers, question words, and filler to find the subject.
    """
    # Remove version patterns
    cleaned = re.sub(r'v?\d+\.\d+(\.\d+)*\S*', '', query)

    stopwords = {
        'what', 'how', 'when', 'where', 'why', 'is', 'are', 'was', 'were',
        'do', 'does', 'did', 'can', 'could', 'will', 'would', 'should',
        'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'new', 'latest', 'current', 'recent', 'about', 'tell', 'me',
        'show', 'find', 'get', 'search', 'look', 'up', 'check',
        'changelog', 'release', 'version', 'update', 'upgrade',
        'documentation', 'docs', 'api', 'breaking', 'change', 'changes',
        'feature', 'features', 'bug', 'fix', 'issue', 'issues',
        'between', 'and', 'or', 'not', 'from', 'has', 'have', 'been',
        'whats', "what's", 'any', 'all', 'some', 'this', 'that',
    }

    words = cleaned.lower().split()
    key_words = [w.strip('?.,!') for w in words if w.strip('?.,!') not in stopwords and len(w.strip('?.,!')) > 1]

    if key_words:
        return key_words[0]

    # Fallback: first word of original query
    parts = query.split()
    return parts[0] if parts else query


def search_context7(query: str, library_name: str) -> List[Dict]:
    """
    Search Context7 for library/framework documentation via mcporter.
    Two-step: resolve library ID, then query docs.
    """
    log(f"Context7: resolving '{library_name}'", "CTX7")

    results = []

    try:
        # Step 1: Resolve library ID
        cmd = [
            os.path.expanduser("~/.npm-global/bin/mcporter"), "call", "context7.resolve-library-id",
            f"query={query}",
            f"libraryName={library_name}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            log(f"Context7 resolve failed: {result.stderr[:200]}", "WARN")
            return []

        resolve_output = result.stdout.strip()
        if not resolve_output:
            log("Context7: No matching libraries", "CTX7")
            return []

        # Extract library ID — pick the best candidate
        library_id = None
        try:
            resolved = json.loads(resolve_output)
            if isinstance(resolved, list) and resolved:
                library_id = resolved[0].get("libraryId") or resolved[0].get("id")
            elif isinstance(resolved, dict):
                library_id = resolved.get("libraryId") or resolved.get("id")
        except json.JSONDecodeError:
            pass

        if not library_id:
            # Parse text output: extract all library IDs with their scores,
            # pick the one with the highest benchmark score.
            # Format is blocks separated by "----------" with lines like:
            #   - Context7-compatible library ID: /org/project
            #   - Benchmark Score: 72.9
            #   - Source Reputation: High
            id_pattern = re.compile(r'library ID:\s*(/[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+)')
            score_pattern = re.compile(r'Benchmark Score:\s*([\d.]+)')
            reputation_pattern = re.compile(r'Source Reputation:\s*(\w+)')

            blocks = resolve_output.split('----------')
            candidates = []
            for block in blocks:
                id_match = id_pattern.search(block)
                score_match = score_pattern.search(block)
                rep_match = reputation_pattern.search(block)
                if id_match:
                    score = float(score_match.group(1)) if score_match else 0.0
                    reputation = rep_match.group(1) if rep_match else "Unknown"
                    # Boost High reputation sources
                    effective_score = score + (10 if reputation == "High" else 0)
                    candidates.append((id_match.group(1), effective_score, score, reputation))

            if candidates:
                candidates.sort(key=lambda c: c[1], reverse=True)
                library_id = candidates[0][0]
                log(f"Context7: {len(candidates)} candidates, best: {library_id} "
                    f"(score={candidates[0][2]}, rep={candidates[0][3]})", "CTX7")

        if not library_id:
            log("Context7: Could not extract library ID from response", "WARN")
            # Return raw resolve output as partial result
            results.append({
                "source": "context7",
                "type": "resolve",
                "content": resolve_output[:1000]
            })
            return results

        log(f"Context7: Resolved library ID → {library_id}", "CTX7")

        # Step 2: Query docs
        cmd = [
            os.path.expanduser("~/.npm-global/bin/mcporter"), "call", "context7.query-docs",
            f"libraryId={library_id}",
            f"query={query}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            log(f"Context7 query-docs failed: {result.stderr[:200]}", "WARN")
            return results

        docs_output = result.stdout.strip()
        if docs_output:
            results.append({
                "source": "context7",
                "type": "docs",
                "library_id": library_id,
                "content": docs_output[:3000]
            })
            log(f"Context7: Got docs ({len(docs_output)} chars)", "CTX7")

    except subprocess.TimeoutExpired:
        log("Context7 search timed out", "WARN")
    except Exception as e:
        log(f"Context7 error: {e}", "ERROR")

    return results


def search_github(query: str, library_name: str = "") -> List[Dict]:
    """
    Search GitHub using gh CLI for repos, releases, and issues.
    Uses library_name for repo search (concise), full query for issues.
    """
    repo_query = library_name or query
    log(f"GitHub: repos='{repo_query}', issues='{query[:50]}'", "GH")

    results = []

    # --- Search repos (use library name, not full query) ---
    try:
        cmd = [
            "gh", "search", "repos", repo_query,
            "--json", "fullName,description,url,stargazersCount,updatedAt",
            "--limit", "5"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode == 0 and result.stdout.strip():
            repos = json.loads(result.stdout)
            for repo in repos:
                results.append({
                    "source": "github",
                    "type": "repo",
                    "name": repo.get("fullName", ""),
                    "description": repo.get("description", ""),
                    "url": repo.get("url", ""),
                    "stars": repo.get("stargazersCount", 0),
                    "updated": repo.get("updatedAt", "")
                })
            log(f"  Repos: {len(repos)} found", "GH")

            # Get releases for the top repo
            if repos and repos[0].get("fullName"):
                top_repo = repos[0]["fullName"]
                try:
                    rel_cmd = [
                        "gh", "release", "list", "-R", top_repo,
                        "--json", "tagName,name,publishedAt,isLatest",
                        "--limit", "10"
                    ]
                    rel_result = subprocess.run(
                        rel_cmd, capture_output=True, text=True, timeout=30
                    )
                    if rel_result.returncode == 0 and rel_result.stdout.strip():
                        releases = json.loads(rel_result.stdout)
                        for rel in releases:
                            results.append({
                                "source": "github",
                                "type": "release",
                                "repo": top_repo,
                                "tag": rel.get("tagName", ""),
                                "name": rel.get("name", ""),
                                "published": rel.get("publishedAt", ""),
                                "latest": rel.get("isLatest", False)
                            })
                        log(f"  Releases ({top_repo}): {len(releases)} found", "GH")
                except Exception as e:
                    log(f"  Releases error: {e}", "WARN")

    except subprocess.TimeoutExpired:
        log("GitHub repo search timed out", "WARN")
    except Exception as e:
        log(f"GitHub repo search error: {e}", "ERROR")

    # --- Search issues ---
    try:
        cmd = [
            "gh", "search", "issues", query,
            "--json", "title,url,state,repository,updatedAt",
            "--limit", "5"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode == 0 and result.stdout.strip():
            issues = json.loads(result.stdout)
            for issue in issues:
                repo_info = issue.get("repository", {})
                repo_name = (
                    repo_info.get("nameWithOwner", "")
                    if isinstance(repo_info, dict)
                    else str(repo_info)
                )
                results.append({
                    "source": "github",
                    "type": "issue",
                    "title": issue.get("title", ""),
                    "url": issue.get("url", ""),
                    "state": issue.get("state", ""),
                    "repo": repo_name,
                    "updated": issue.get("updatedAt", "")
                })
            log(f"  Issues: {len(issues)} found", "GH")

    except subprocess.TimeoutExpired:
        log("GitHub issue search timed out", "WARN")
    except Exception as e:
        log(f"GitHub issue search error: {e}", "ERROR")

    return results


def search_database(query: str, db_name: str, n: int = 10) -> Dict:
    """
    Search a single database using doc-index MCP tool.
    Returns search results with metadata.
    """
    try:
        db_path = f"{DOC_INDEX_BASE}/{db_name}/index.db"

        # Check if database exists
        if not os.path.exists(db_path):
            return {"db": db_name, "error": "Database not found", "results": []}

        # Call doc-index.search via mcporter
        mcporter = os.path.expanduser("~/.npm-global/bin/mcporter")
        cmd = [
            mcporter, "call", "doc-index.search",
            f"query={query}",
            f"n={n}",
            f"db={db_name}"
        ]

        # Use relational query routing for chat-sessions
        if db_name == "chat-sessions":
            cmd.append("mode=auto")

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            return {"db": db_name, "error": result.stderr, "results": []}

        # Parse JSON response into typed chunks
        try:
            stdout = result.stdout.strip()
            if not stdout:
                return {"db": db_name, "results": [], "typed_chunks": [], "error": None}
            search_results = json.loads(stdout)
            results_list = search_results.get("results", []) if isinstance(search_results, dict) else search_results
            typed_chunks = parse_search_results(search_results, db_name)
            return {"db": db_name, "results": results_list, "typed_chunks": typed_chunks, "error": None}
        except json.JSONDecodeError:
            return {"db": db_name, "error": "Failed to parse response", "results": [], "typed_chunks": []}

    except subprocess.TimeoutExpired:
        return {"db": db_name, "error": "Search timeout", "results": []}
    except Exception as e:
        return {"db": db_name, "error": str(e), "results": []}


def fetch_chunk_content(db_name: str, chunk_id: int) -> Optional[str]:
    """Fetch full content for a single chunk via doc-index get_chunk."""
    try:
        mcporter = os.path.expanduser("~/.npm-global/bin/mcporter")
        cmd = [mcporter, "call", "doc-index.get_chunk", f"chunk_id={chunk_id}", f"db={db_name}"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout.strip())
            return data.get("content", "")
    except Exception as e:
        log(f"Failed to fetch chunk {chunk_id} from {db_name}: {e}", "WARN")
    return None


def fetch_content_for_strong_matches(tier_results: List[Tuple[str, List[Dict]]],
                                      tier_c_knowledge: Optional[List[Dict]] = None) -> int:
    """
    Fetch actual content for all strong-scoring chunks (>= STRONG_THRESHOLD).
    Uses ThreadPoolExecutor with MAX_CONCURRENT_SEARCHES for concurrency.
    Mutates chunk dicts in-place, adding 'content' field.
    Returns count of chunks fetched.
    """
    to_fetch = []

    # Collect strong chunks from tier results
    for _, db_results in tier_results:
        for db_result in db_results:
            db_name = db_result["db"]
            for chunk in db_result.get("results", []):
                if chunk.get("score", 0) >= STRONG_THRESHOLD:
                    to_fetch.append((db_name, chunk))

    # Collect strong chunks from Tier C knowledge
    for chunk in (tier_c_knowledge or []):
        if chunk.get("score", 0) >= STRONG_THRESHOLD and chunk.get("confidence_weight", 0) > 0:
            db_name = chunk.get("_source_db", "chat-sessions")
            to_fetch.append((db_name, chunk))

    if not to_fetch:
        return 0

    log(f"Fetching content for {len(to_fetch)} strong matches", "FETCH")
    fetched = 0

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_SEARCHES) as executor:
        future_to_chunk = {
            executor.submit(fetch_chunk_content, db_name, chunk.get("chunk_id", 0)): chunk
            for db_name, chunk in to_fetch
        }
        for future in as_completed(future_to_chunk):
            chunk = future_to_chunk[future]
            try:
                content = future.result()
                if content:
                    chunk["content"] = content
                    fetched += 1
            except Exception as e:
                log(f"Content fetch error: {e}", "WARN")

    log(f"Fetched content for {fetched}/{len(to_fetch)} strong matches", "FETCH")
    return fetched


def search_tier(query: str, tier: List[str], tier_name: str) -> Tuple[str, List[Dict]]:
    """
    Search a tier of databases concurrently (max MAX_CONCURRENT_SEARCHES).
    Returns tier name and combined results.
    """
    log(f"Searching {tier_name}: {len(tier)} databases", "SEARCH")

    all_results = []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_SEARCHES) as executor:
        # Submit all searches for this tier
        future_to_db = {
            executor.submit(search_database, query, db_name): db_name
            for db_name in tier
        }

        # Collect results as they complete
        for future in as_completed(future_to_db):
            db_name = future_to_db[future]
            try:
                result = future.result()
                if result["results"]:
                    all_results.append(result)
                    log(f"  {db_name}: {len(result['results'])} results", "SEARCH")
                elif result.get("error"):
                    log(f"  {db_name}: {result['error']}", "WARN")
            except Exception as e:
                log(f"  {db_name}: {str(e)}", "ERROR")

    return tier_name, all_results


def classify_chat_chunks(query: str, chunks: list) -> list:
    """
    Run Tier C chunks through LLM reasoning gate.
    Classifies each chunk's epistemic quality.
    Returns chunks with added 'epistemic_class' and 'confidence_weight' fields.
    """
    if not chunks:
        return []

    # Filter to high-scoring chunks only
    eligible = [c for c in chunks if c.get("score", 0) >= REASONING_GATE_THRESHOLD]

    if not eligible:
        for chunk in chunks:
            chunk["epistemic_class"] = "conversational"
            chunk["confidence_weight"] = 0.0
        log("Reasoning gate: no chunks above threshold, all conversational", "GATE")
        return chunks

    # Limit to max chunks (cost control)
    eligible = eligible[:REASONING_GATE_MAX_CHUNKS]

    # Build classification prompt
    chunk_text = ""
    for i, chunk in enumerate(eligible):
        content = chunk.get("content", "")[:300]
        chunk_text += f"[ID: {i}] {content}\n\n"

    prompt = (
        "You are classifying chat conversation chunks for epistemic quality.\n"
        "For each chunk, determine if it contains actual knowledge or is just conversation.\n\n"
        f"Query context: {query}\n\n"
        "Classify each chunk as ONE of:\n"
        "- factual: Contains verifiable facts, data, statistics, definitions\n"
        "- research: Contains web search results, tool output, or external data\n"
        "- decision: A specific decision or conclusion was reached\n"
        "- procedural: Step-by-step instructions or how-to guidance\n"
        "- conversational: Discussion, opinions, questions, brainstorming, small talk\n"
        "- echo: Restates or references something said earlier, circular\n\n"
        'Return ONLY a JSON array: [{"chunk_id": 0, "class": "factual|research|decision|procedural|conversational|echo"}, ...]\n\n'
        f"Chunks:\n{chunk_text}"
    )

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512,
                "temperature": 0.1,
            },
            headers={"Content-Type": "application/json"},
            timeout=REASONING_GATE_TIMEOUT,
        )

        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"].strip()

            # Extract JSON from response (may have markdown code blocks)
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                classifications = json.loads(json_match.group())
            else:
                raise ValueError("No JSON array found in response")

            # Apply classifications to eligible chunks
            class_map = {}
            for c in classifications:
                cid = c.get("chunk_id", -1)
                cls = c.get("class", "conversational")
                if cls not in EPISTEMIC_WEIGHTS:
                    cls = "conversational"
                class_map[cid] = cls

            eligible_ids = set(id(c) for c in eligible)
            for i, chunk in enumerate(eligible):
                cls = class_map.get(i, "conversational")
                chunk["epistemic_class"] = cls
                chunk["confidence_weight"] = EPISTEMIC_WEIGHTS[cls]

            # Mark non-eligible chunks as conversational
            for chunk in chunks:
                if id(chunk) not in eligible_ids:
                    chunk["epistemic_class"] = "conversational"
                    chunk["confidence_weight"] = 0.0

            classified_counts = {}
            for chunk in chunks:
                cls = chunk.get("epistemic_class", "conversational")
                classified_counts[cls] = classified_counts.get(cls, 0) + 1
            log(f"Reasoning gate classified: {classified_counts}", "GATE")

            return chunks
        else:
            log(f"Reasoning gate LLM error ({response.status_code}), failing safe", "WARN")

    except requests.exceptions.Timeout:
        log("Reasoning gate timed out, failing safe", "WARN")
    except Exception as e:
        log(f"Reasoning gate error: {e}, failing safe", "WARN")

    # Fail safe: all Tier C → conversational (zero weight)
    for chunk in chunks:
        chunk["epistemic_class"] = "conversational"
        chunk["confidence_weight"] = 0.0
    log("Reasoning gate: all chunks defaulted to conversational (fail-safe)", "GATE")
    return chunks


def critic_evaluate(
    query: str,
    tier_results: List[Tuple[str, List[Dict]]],
    classification: Dict,
    ideator_output: Dict,
    github_results: List[Dict] = None,
    context7_results: List[Dict] = None,
    tier_c_knowledge: List[Dict] = None,
) -> Dict:
    """
    Critic stage — hybrid deterministic scoring + Opus LLM judgment.

    Layer 1: Deterministic scoring via SearchScorer (fast, cheap)
    Layer 2: Opus LLM judgment (only if needed)

    Returns: {
        "score": SearchScore object,
        "llm_evaluation": dict or None,
        "action": "pass" | "revisor" | "return_with_gaps",
        "gaps": [...],
    }
    """
    log("Critic: evaluating results", "CRITIC")

    threshold_level = classification.get("threshold_level", "moderate")
    entities = ideator_output.get("entities", [])
    expected_count = ideator_output.get("expected_count")
    expected_items = ideator_output.get("expected_items")

    # Build unified SearchResult list from all sources
    search_results = []

    # Doc-index results
    for tier_name, db_results in tier_results:
        source_tag = "tier_0" if "0" in tier_name else "tier_c_knowledge"
        for db_result in db_results:
            for chunk in db_result.get("results", []):
                content = chunk.get("content", chunk.get("heading", ""))
                if not content:
                    content = f"{chunk.get('heading', '')} {chunk.get('filename', '')}"
                search_results.append(SearchResult(
                    content=content,
                    source=source_tag,
                    score=chunk.get("score", 0),
                ))

    # Tier C knowledge
    for chunk in (tier_c_knowledge or []):
        content = chunk.get("content", chunk.get("heading", ""))
        search_results.append(SearchResult(
            content=content,
            source="tier_c_knowledge",
            score=chunk.get("score", 0),
        ))

    # GitHub results
    for r in (github_results or []):
        content = f"{r.get('name', '')} {r.get('description', '')} {r.get('title', '')}"
        search_results.append(SearchResult(
            content=content,
            source="github_official",
        ))

    # Context7 results
    for r in (context7_results or []):
        search_results.append(SearchResult(
            content=r.get("content", ""),
            source="context7",
        ))

    # === Layer 1: Deterministic scoring ===
    scorer = SearchScorer(threshold_level=threshold_level)
    score = scorer.score(
        query=query,
        entities=entities,
        expected_count=expected_count,
        results=search_results,
        expected_items=expected_items,
    )

    log(f"Critic deterministic: {score.status} (overall={score.overall:.1f}, "
        f"rel={score.relevance:.0f}, comp={score.completeness:.0f}, "
        f"auth={score.authority:.0f}, cons={score.consistency:.0f})", "CRITIC")

    if score.violations:
        for v in score.violations:
            log(f"  Violation: {v}", "CRITIC")

    # For simple queries that pass deterministic scoring, skip LLM
    if classification.get("skip_critic") and score.status == "PASS":
        return {
            "score": score,
            "llm_evaluation": None,
            "action": "pass",
            "gaps": score.gaps,
        }

    # === Layer 2: Opus LLM judgment (if needed) ===
    llm_eval = None
    if score.status in ("CONDITIONAL", "FAIL") or not classification.get("skip_critic"):
        log("Critic: invoking Opus LLM for judgment", "CRITIC")

        # Build top results summary for LLM
        top_content = []
        for sr in search_results[:15]:
            if sr.content.strip():
                top_content.append(f"[{sr.source}] {sr.content[:300]}")

        prompt = f"""You are evaluating search results for completeness and accuracy.

Original query: "{query}"
Expected items: {expected_count or "unknown"}
Entities extracted: {entities}
Deterministic score: overall={score.overall:.1f}%, relevance={score.relevance:.0f}%, completeness={score.completeness:.0f}%, authority={score.authority:.0f}%, consistency={score.consistency:.0f}%
Status: {score.status}
Violations: {score.violations}
Gaps: {score.gaps}

Top results:
{chr(10).join(top_content[:10])}

Evaluate:
1. Do these results fully answer the original query?
2. If the query asks for a specific count of items, list each item found and identify which are missing.
3. Are there contradictions between results from different sources?
4. CRITICAL RULE: If information is NOT FOUND, say "NOT FOUND in searched sources." NEVER say "does not exist" or "X does not have Y."

Return ONLY valid JSON, no markdown fences:
{{"answers_query": true, "completeness": "complete", "items_found": [], "items_missing": [], "contradictions": [], "confidence": "high", "action": "pass"}}

Valid actions: "pass", "revisor", "return_with_gaps"
Use "revisor" if items are missing and more searching could find them.
Use "return_with_gaps" if the search is exhausted but incomplete.
Use "pass" if the results answer the query."""

        try:
            resp = requests.post(
                CLAUDE_PROXY_URL,
                json={
                    "model": "claude-opus-4-6",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 500,
                    "temperature": 0,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = re.sub(r"^```\w*\n?", "", content)
                    content = re.sub(r"\n?```$", "", content)
                    content = content.strip()
                llm_eval = json.loads(content)
                log(f"Critic LLM: action={llm_eval.get('action')}, "
                    f"completeness={llm_eval.get('completeness')}, "
                    f"confidence={llm_eval.get('confidence')}", "CRITIC")
            else:
                log(f"Critic LLM call failed ({resp.status_code})", "WARN")
        except Exception as e:
            log(f"Critic LLM error: {e}", "WARN")

    # Determine final action
    # Deterministic scoring is the primary gate. LLM is advisory.
    # If deterministic says PASS, LLM can only downgrade to return_with_gaps, not revisor.
    if score.status == "PASS":
        if llm_eval and llm_eval.get("action") == "revisor":
            # LLM disagrees with PASS — return results but note the gaps
            action = "return_with_gaps"
            gaps = llm_eval.get("items_missing", [])
            log("Critic: deterministic PASS overrides LLM revisor → return_with_gaps", "CRITIC")
        else:
            action = "pass"
            gaps = []
    elif llm_eval:
        action = llm_eval.get("action", "return_with_gaps")
        gaps = llm_eval.get("items_missing", score.gaps)
    elif score.status == "CONDITIONAL":
        action = "return_with_gaps"
        gaps = score.gaps
    else:
        action = "revisor"
        gaps = score.gaps

    return {
        "score": score,
        "llm_evaluation": llm_eval,
        "action": action,
        "gaps": gaps,
    }


def revisor_search(
    query: str,
    gaps: List[str],
    classification: Dict,
    sources_already_used: List[str],
) -> Dict:
    """
    Revisor stage — targeted follow-up search for specific gaps.

    Generates queries for each missing item, routes to sources NOT primary
    in the first pass, returns additional results.

    Returns: { "additional_results": {...}, "queries_used": [...] }
    """
    log(f"Revisor: filling {len(gaps)} gaps", "REVISOR")

    additional_tier_results = []
    additional_github = []
    queries_used = []

    for gap in gaps:
        # Generate targeted query from gap description
        targeted_query = f"{query} {gap}"
        queries_used.append(targeted_query)
        log(f"  Gap query: '{targeted_query[:60]}'", "REVISOR")

        # Try GitHub if not already used
        if not classification.get("sources", {}).get("github") and "github" not in sources_already_used:
            library_name = extract_library_name(query)
            results = search_github(targeted_query, library_name)
            additional_github.extend(results)

        # Search lower-tier doc-indexes with the gap-specific query
        tier_name, tier_results = search_tier(targeted_query, TIER_2 + TIER_3, "Revisor Tier 2+3")
        additional_tier_results.append((tier_name, tier_results))

    log(f"Revisor: found {len(additional_github)} GitHub, "
        f"{len(additional_tier_results)} tier results", "REVISOR")

    return {
        "additional_tier_results": additional_tier_results,
        "additional_github": additional_github,
        "queries_used": queries_used,
    }


def reason_about_gaps(tier_results: List[Tuple[str, List[Dict]]], query: str,
                      classification: Optional[Dict] = None,
                      github_results: Optional[List[Dict]] = None,
                      context7_results: Optional[List[Dict]] = None,
                      tier_c_knowledge: Optional[List[Dict]] = None,
                      tier_c_context: Optional[List[Dict]] = None) -> Dict:
    """
    Analyze search results to identify gaps based on similarity scores.
    Considers external source results, query classification, and Tier C
    epistemic classification to avoid false confidence inflation.
    """
    strong_matches = []
    moderate_matches = []
    all_chunks = 0

    # Count Tier 0/2/3 chunks
    # Strong matches require both high score AND actual content (fetched separately)
    for _, db_results in tier_results:
        for db_result in db_results:
            for chunk in db_result.get("results", []):
                all_chunks += 1
                score = chunk.get("score", 0)
                has_content = bool(chunk.get("content", "").strip())
                if score >= STRONG_THRESHOLD and has_content:
                    strong_matches.append((db_result["db"], chunk))
                elif score >= MODERATE_THRESHOLD:
                    moderate_matches.append((db_result["db"], chunk))

    # Count Tier C knowledge chunks (passed reasoning gate)
    tc_knowledge = tier_c_knowledge or []
    tc_context = tier_c_context or []

    for chunk in tc_knowledge:
        score = chunk.get("score", 0)
        weight = chunk.get("confidence_weight", 0)
        has_content = bool(chunk.get("content", "").strip())
        if score >= STRONG_THRESHOLD and weight > 0 and has_content:
            strong_matches.append((chunk.get("_source_db", "chat"), chunk))
        elif score >= MODERATE_THRESHOLD and weight > 0:
            moderate_matches.append((chunk.get("_source_db", "chat"), chunk))

    # Build tier_c_stats
    tier_c_stats = {
        "total": len(tc_knowledge) + len(tc_context),
        "factual": 0, "research": 0, "decision": 0,
        "procedural": 0, "conversational": 0, "echo": 0,
    }
    for chunk in tc_knowledge + tc_context:
        cls = chunk.get("epistemic_class", "conversational")
        if cls in tier_c_stats:
            tier_c_stats[cls] += 1

    reasoning = {
        "total_chunks": all_chunks,
        "strong_matches": len(strong_matches),
        "moderate_matches": len(moderate_matches),
        "gaps_identified": [],
        "web_search_needed": False,
        "web_search_query": None,
        "confidence": "low",
        "github_results_count": len(github_results) if github_results else 0,
        "context7_results_count": len(context7_results) if context7_results else 0,
        "tier_c_stats": tier_c_stats,
        "auto_verify": False,
    }

    # Check if external sources were flagged but returned nothing
    external_flagged = classification and (
        classification.get("github") or classification.get("context7")
    )
    has_external = bool(github_results) or bool(context7_results)

    # Base confidence from doc-index scores (Tier 0 + Tier C knowledge)
    if len(strong_matches) >= 5:
        reasoning["confidence"] = "high"
        reasoning["gaps_identified"].append(
            f"{len(strong_matches)} strong matches found locally (score >= {STRONG_THRESHOLD})")

    elif len(strong_matches) >= 1 or len(moderate_matches) >= 5:
        reasoning["confidence"] = "medium"
        if is_local_intent(query) and (len(strong_matches) >= 1 or len(moderate_matches) >= 10):
            reasoning["web_search_needed"] = False
            reasoning["gaps_identified"].append(
                f"Local intent query with {len(strong_matches)} strong, "
                f"{len(moderate_matches)} moderate matches — web search suppressed")
        else:
            reasoning["web_search_needed"] = True
            reasoning["web_search_query"] = query
            reasoning["gaps_identified"].append(
                f"Some relevant local context ({len(strong_matches)} strong, "
                f"{len(moderate_matches)} moderate) but gaps likely")

    else:
        reasoning["confidence"] = "low"
        reasoning["web_search_needed"] = True
        reasoning["web_search_query"] = query
        reasoning["gaps_identified"].append(
            f"No strong matches locally ({len(moderate_matches)} moderate, "
            f"{all_chunks} total chunks below relevance threshold)")

    # Auto-verify flag: conversation dominates over verified sources
    if tc_context and len(tc_context) > (len(strong_matches) + len(tc_knowledge)) * 2:
        reasoning["auto_verify"] = True
        reasoning["web_search_needed"] = True
        reasoning["web_search_query"] = query
        reasoning["gaps_identified"].append(
            f"High discussion volume ({len(tc_context)} conversational chunks) "
            f"with low external validation ({len(strong_matches)} verified) "
            f"— forcing web verification")

    # Adjust confidence based on external sources
    if external_flagged and not has_external:
        # Query needed external data but we got nothing — downgrade
        if reasoning["confidence"] == "high":
            reasoning["confidence"] = "medium"
            reasoning["web_search_needed"] = True
            reasoning["web_search_query"] = query
            reasoning["gaps_identified"].append(
                "External sources flagged but returned no results — downgraded from high")

    elif has_external:
        # External sources provided data — boost confidence
        external_count = (len(github_results or []) + len(context7_results or []))
        reasoning["gaps_identified"].append(
            f"{external_count} external source results (GitHub/Context7)")
        if reasoning["confidence"] == "low" and external_count >= 2:
            reasoning["confidence"] = "medium"
            reasoning["web_search_needed"] = False

    return reasoning


def _protocol_error(error_type: str, message: str) -> Dict:
    """Build a standardized error response matching the JSON contract."""
    return {
        "authorized": False,
        "prompt": None,
        "flags_found": [],
        "critique": message,
        "query_hash": "",
        "audit_logged": False,
        "error": error_type
    }


def submit_to_protocol_agent(query: str) -> Dict:
    """
    Submit web search query to Protocol Agent for DLP review.
    Calls dlp_scanner.py as a subprocess and parses JSON response.
    """
    log(f"Submitting to Protocol Agent: {query[:50]}...", "DLP")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    scanner_path = os.path.join(script_dir, "dlp_scanner.py")

    try:
        result = subprocess.run(
            ["python3", scanner_path, query],
            capture_output=True,
            text=True,
            timeout=60
        )

        stdout = result.stdout
        marker = "--- JSON OUTPUT ---"

        if marker in stdout:
            json_text = stdout.split(marker, 1)[1].strip()
            response = json.loads(json_text)

            if "authorized" not in response:
                log("Protocol Agent response missing 'authorized' field", "ERROR")
                return _protocol_error("parse_error", "Missing 'authorized' field in response")

            return response
        else:
            log(f"Protocol Agent output missing JSON marker. stdout length: {len(stdout)}", "ERROR")
            return _protocol_error("parse_error", "No JSON marker in Protocol Agent output")

    except subprocess.TimeoutExpired:
        log("Protocol Agent timed out after 60s", "ERROR")
        return _protocol_error("sonnet_unavailable", "Protocol Agent subprocess timed out")

    except json.JSONDecodeError as e:
        log(f"Failed to parse Protocol Agent JSON: {e}", "ERROR")
        return _protocol_error("parse_error", f"JSON parse error: {str(e)}")

    except Exception as e:
        log(f"Protocol Agent exception: {str(e)}", "ERROR")
        return _protocol_error("unknown", str(e))


def _heuristic_sanitize(query: str, flags: List[str]) -> str:
    """Fallback heuristic sanitization when Sonnet is unavailable."""
    revised = query

    for flag in flags:
        if flag == "IP_private":
            revised = re.sub(
                r'\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b',
                '[SERVER]', revised)
        elif flag == "localhost":
            revised = re.sub(r'\blocalhost\b', 'local system', revised)
        elif flag == "internal_path":
            revised = re.sub(r'/home/[^/\s]+/|/root/|/etc/|/var/lib/', '[PATH] ', revised)
        elif flag in ("SSN", "SSN_no_dash", "credit_card", "password_field",
                       "private_key_header", "PHI_keyword"):
            return f"Cannot search -- query contains critical sensitive content ({flag})"
        elif flag in ("API_key_generic", "bearer_token", "bank_account", "routing_number", "EIN"):
            return f"Cannot search -- query contains high-severity sensitive content ({flag})"

    return revised


def retry_with_protocol_agent(original_query: str, critique: str, flags: List[str], attempt: int) -> str:
    """
    Rework query based on Protocol Agent critique using Claude Sonnet.
    Falls back to heuristic sanitization if Sonnet is unavailable.
    """
    log(f"Retry attempt {attempt}/{MAX_RETRY_ATTEMPTS} - Reworking query via Sonnet", "DLP")

    try:
        payload = {
            "model": CLAUDE_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a query sanitization assistant. A DLP scanner denied "
                        "a web search query. Rewrite the query to remove the flagged "
                        "sensitive content while preserving the search intent.\n\n"
                        "Rules:\n"
                        "- Remove or replace ALL flagged patterns\n"
                        "- Replace private IPs with generic terms like 'server'\n"
                        "- Remove PII, credentials, internal paths entirely\n"
                        "- Keep the core search intent intact\n"
                        "- Return ONLY the rewritten query string, nothing else\n"
                        "- If the query cannot be sanitized (the entire purpose is to "
                        "search for PII), return the single word: UNSANITIZABLE"
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Original query: {original_query}\n\n"
                        f"DLP flags found: {', '.join(flags)}\n\n"
                        f"DLP critique: {critique}\n\n"
                        f"Attempt: {attempt} of {MAX_RETRY_ATTEMPTS}\n\n"
                        "Rewrite this query to pass DLP review."
                    )
                }
            ],
            "max_tokens": 256,
            "temperature": 0.1
        }

        response = requests.post(
            CLAUDE_PROXY_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            revised = result["choices"][0]["message"]["content"].strip()

            if revised == "UNSANITIZABLE":
                log("Sonnet determined query is unsanitizable", "DLP")
                return f"Cannot search -- query contains irreducible sensitive content: {', '.join(flags)}"

            log(f"Sonnet reworked query: {revised[:80]}...", "DLP")
            return revised
        else:
            log(f"Sonnet rework failed ({response.status_code}), falling back to heuristics", "WARN")

    except Exception as e:
        log(f"Sonnet rework exception: {e}, falling back to heuristics", "WARN")

    return _heuristic_sanitize(original_query, flags)


def _get_brave_api_key() -> Optional[str]:
    """Read Brave API key from OpenClaw config."""
    config_paths = [
        "/home/ollie/.openclaw/openclaw.json",
        "/home/ollie/openclaw-data/openclaw-staging.json"
    ]
    for path in config_paths:
        try:
            with open(path) as f:
                config = json.load(f)
            return config["tools"]["web"]["search"]["apiKey"]
        except Exception:
            continue
    return None


def execute_web_search(query: str) -> List[Dict]:
    """
    Execute web search via Brave Search API directly (bypasses tool system).
    web_search is denied at the tool level -- this is the only path to web.
    """
    log(f"Executing web search: {query[:50]}...", "WEB")

    api_key = _get_brave_api_key()
    if not api_key:
        log("Cannot find Brave API key in OpenClaw config", "ERROR")
        return []

    try:
        response = requests.get(
            "http://127.0.0.1:3458/res/v1/web/search",
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key
            },
            params={"q": query, "count": 10},
            timeout=30
        )

        if response.status_code != 200:
            log(f"Brave API error: {response.status_code} - {response.text[:200]}", "ERROR")
            return []

        data = response.json()
        results = []
        for item in data.get("web", {}).get("results", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "description": item.get("description", "")
            })
        return results

    except Exception as e:
        log(f"Web search exception: {str(e)}", "ERROR")
        return []


def synthesize_results(tier_results: List[Tuple[str, List[Dict]]],
                       web_results: Optional[List[Dict]],
                       reasoning: Dict,
                       github_results: Optional[List[Dict]] = None,
                       context7_results: Optional[List[Dict]] = None,
                       tier_c_knowledge: Optional[List[Dict]] = None,
                       tier_c_context: Optional[List[Dict]] = None) -> Dict:
    """
    Combine all results into final response with citations.
    """
    response = {
        "query": "",
        "timestamp": datetime.now().isoformat(),
        "indexed_results": [],
        "context_results": [],
        "github_results": github_results or [],
        "context7_results": context7_results or [],
        "web_results": web_results or [],
        "reasoning": reasoning,
        "sources": []
    }

    # Collect indexed results with sources
    for tier_name, results in tier_results:
        for db_result in results:
            db_name = db_result["db"]
            for chunk in db_result.get("results", []):
                content = chunk.get("content", "")
                preview = content[:200] + "..." if content.strip() else chunk.get("heading", "(no content)")
                response["indexed_results"].append({
                    "source_db": db_name,
                    "chunk_id": chunk.get("chunk_id"),
                    "heading": chunk.get("heading"),
                    "filename": chunk.get("filename"),
                    "score": chunk.get("score"),
                    "content_preview": preview
                })
                response["sources"].append(f"{db_name}/{chunk.get('filename', 'unknown')}")

    # Add Tier C context results
    for chunk in (tier_c_knowledge or []) + (tier_c_context or []):
        response["context_results"].append({
            "source_db": chunk.get("_source_db", "chat"),
            "chunk_id": chunk.get("chunk_id"),
            "heading": chunk.get("heading"),
            "score": chunk.get("score"),
            "epistemic_class": chunk.get("epistemic_class", "unknown"),
            "confidence_weight": chunk.get("confidence_weight", 0),
            "content_preview": chunk.get("content", "")[:200] + "..." if chunk.get("content", "").strip() else chunk.get("heading", "(no content)")
        })
        if chunk.get("confidence_weight", 0) > 0:
            response["sources"].append(
                f"{chunk.get('_source_db', 'chat')}/{chunk.get('filename', 'unknown')}")

    # Add GitHub sources
    for gh in (github_results or []):
        if gh.get("type") == "repo":
            response["sources"].append(f"github/{gh.get('name', 'unknown')}")
        elif gh.get("type") == "issue":
            response["sources"].append(f"github/issue/{gh.get('repo', 'unknown')}")

    # Add Context7 sources
    for c7 in (context7_results or []):
        response["sources"].append(f"context7/{c7.get('library_id', 'unknown')}")

    # Non-existence guard: add note if results are incomplete
    critic_result = reasoning.get("critic_result")
    if critic_result:
        score = critic_result.get("score")
        if score and hasattr(score, "completeness") and score.completeness < 50:
            response["completeness_note"] = (
                "NOTE: Some aspects of this query could not be fully answered "
                "from the sources searched. This does not mean the information "
                "does not exist — it may be in sources not yet indexed or searched."
            )
        if critic_result.get("gaps"):
            response["gaps"] = critic_result["gaps"]
        # Convert SearchScore to dict for JSON serialization
        if score and hasattr(score, "summary_dict"):
            reasoning["critic_result"] = {
                "score": score.summary_dict(),
                "llm_evaluation": critic_result.get("llm_evaluation"),
                "action": critic_result.get("action"),
                "gaps": critic_result.get("gaps"),
            }

    return response


JINA_FETCH_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "jina-fetch", "scripts", "fetch_and_save.py"
)

SKIP_EXTENSIONS = {'.pdf', '.jpg', '.jpeg', '.png', '.gif', '.zip', '.tar', '.gz', '.mp4', '.mp3'}
SKIP_DOMAINS = {'youtube.com', 'youtu.be', 'twitter.com', 'x.com', 'facebook.com', 'instagram.com'}
MAX_ARCHIVE_URLS = 3


def archive_web_results(web_results: List[Dict]) -> None:
    """Fire-and-forget: archive top web result URLs via jina-fetch to archive/drop/."""
    if not web_results:
        return

    urls_to_archive = []
    for result in web_results:
        url = result.get("url", "")
        if not url:
            continue
        lower_url = url.lower()
        if any(lower_url.endswith(ext) for ext in SKIP_EXTENSIONS):
            continue
        if any(domain in lower_url for domain in SKIP_DOMAINS):
            continue
        urls_to_archive.append(url)
        if len(urls_to_archive) >= MAX_ARCHIVE_URLS:
            break

    if not urls_to_archive:
        return

    log(f"Archiving {len(urls_to_archive)} web results via jina-fetch", "ARCHIVE")

    try:
        cmd = ["python3", JINA_FETCH_SCRIPT] + urls_to_archive
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        log(f"Archive subprocess launched for {len(urls_to_archive)} URLs", "ARCHIVE")
    except Exception as e:
        log(f"Failed to launch archive subprocess: {e}", "WARN")


def main():
    # Parse --force-web flag
    force_web = "--force-web" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--force-web"]

    if not args:
        print("Usage: python3 rag_orchestrator.py [--force-web] \"<search query>\"")
        sys.exit(1)

    query = args[0]
    print(f"\n{'='*60}")
    print(f"RAG-SEARCH: {query}")
    if force_web:
        print("  [--force-web: web search will be forced regardless of confidence]")
    print(f"{'='*60}\n")

    # === Step 1: VVP — Classify query, determine complexity + routing ===
    classification = classify_query(query)

    # === Step 1b: Ideator — Expand query (skip for simple lookups) ===
    ideator_output = expand_query(query, classification)
    expanded_queries = ideator_output.get("queries", [query])
    primary_query = expanded_queries[0]  # original or first expanded

    # === Step 2: Start ALL routed external sources in parallel ===
    external_executor = ThreadPoolExecutor(max_workers=2)
    github_future = None
    context7_future = None

    library_name = extract_library_name(query)
    sources = classification.get("sources", {})

    if sources.get("github"):
        github_future = external_executor.submit(search_github, primary_query, library_name)
    if sources.get("context7"):
        context7_future = external_executor.submit(search_context7, primary_query, library_name)

    # === Step 3: Search Tier 0 and Tier C in parallel ===
    all_tier_results = []
    tier_c_knowledge = []
    tier_c_context = []

    with ThreadPoolExecutor(max_workers=2) as tier_executor:
        tier_0_future = tier_executor.submit(search_tier, query, TIER_0, "Tier 0")
        tier_c_future = tier_executor.submit(search_tier, query, TIER_C, "Tier C")

        tier_0_name, tier_0_results = tier_0_future.result()
        tier_c_name, tier_c_results = tier_c_future.result()

    all_tier_results.append((tier_0_name, tier_0_results))

    # === Step 3b: Classify Tier C by metadata (no LLM call) ===
    tier_c_all_chunks = []
    for db_result in tier_c_results:
        # Use typed chunks if available, fall back to raw
        typed = db_result.get("typed_chunks", [])
        if typed:
            for tc in typed:
                # Convert back to dict for compatibility with downstream code
                chunk_dict = {
                    "chunk_id": tc.chunk_id,
                    "heading": tc.heading,
                    "filename": tc.filename,
                    "content_type": tc.content_type,
                    "score": tc.score,
                    "content": tc.content,
                    "_source_db": tc.source_db,
                    "epistemic_class": tc.epistemic_class.value,
                    "confidence_weight": tc.confidence_weight,
                    "sensitivity_flags": [f.value for f in tc.sensitivity_flags],
                }
                tier_c_all_chunks.append(chunk_dict)
        else:
            for chunk in db_result.get("results", []):
                chunk["_source_db"] = db_result["db"]
                chunk["epistemic_class"] = "conversational"
                chunk["confidence_weight"] = 0.0
                tier_c_all_chunks.append(chunk)

    if tier_c_all_chunks:
        tier_c_knowledge = [c for c in tier_c_all_chunks if c.get("confidence_weight", 0) > 0]
        tier_c_context = [c for c in tier_c_all_chunks if c.get("confidence_weight", 0) == 0]
        log(f"Tier C classified by metadata: {len(tier_c_knowledge)} knowledge, {len(tier_c_context)} conversational (no LLM call)", "GATE")

    # Quick gap check after Tier 0 + Tier C knowledge
    quick_reasoning = reason_about_gaps(
        all_tier_results, query,
        tier_c_knowledge=tier_c_knowledge,
        tier_c_context=tier_c_context
    )

    if quick_reasoning["confidence"] in ["low", "medium"]:
        tier_2_name, tier_2_results = search_tier(query, TIER_2, "Tier 2")
        all_tier_results.append((tier_2_name, tier_2_results))
        quick_reasoning = reason_about_gaps(
            all_tier_results, query,
            tier_c_knowledge=tier_c_knowledge,
            tier_c_context=tier_c_context
        )

    if quick_reasoning["confidence"] in ["low", "medium"]:
        tier_3_name, tier_3_results = search_tier(query, TIER_3, "Tier 3")
        all_tier_results.append((tier_3_name, tier_3_results))

    # === Step 4: Collect ALL external source results ===
    github_results = []
    context7_results = []

    if github_future:
        try:
            github_results = github_future.result(timeout=60)
        except Exception as e:
            log(f"GitHub search failed: {e}", "ERROR")

    if context7_future:
        try:
            context7_results = context7_future.result(timeout=60)
        except Exception as e:
            log(f"Context7 search failed: {e}", "ERROR")

    external_executor.shutdown(wait=True)

    # === Step 4.5: Fetch content for strong-scoring chunks ===
    fetch_content_for_strong_matches(all_tier_results, tier_c_knowledge)

    # === Step 5: Full gap analysis (backward compat) + Critic evaluation ===
    reasoning = reason_about_gaps(
        all_tier_results, query,
        classification=classification,
        github_results=github_results,
        context7_results=context7_results,
        tier_c_knowledge=tier_c_knowledge,
        tier_c_context=tier_c_context
    )

    # === Step 5b: Critic evaluation (new — replaces gap analysis for decisions) ===
    critic_result = None
    if not classification.get("skip_critic"):
        critic_result = critic_evaluate(
            query=query,
            tier_results=all_tier_results,
            classification=classification,
            ideator_output=ideator_output,
            github_results=github_results,
            context7_results=context7_results,
            tier_c_knowledge=tier_c_knowledge,
        )
        reasoning["critic_result"] = critic_result

        # === Step 5c: Revisor — if Critic says gaps need filling ===
        if critic_result["action"] == "revisor" and critic_result["gaps"]:
            sources_used = [s for s, v in classification.get("sources", {}).items() if v]
            revisor_results = revisor_search(
                query=query,
                gaps=critic_result["gaps"],
                classification=classification,
                sources_already_used=sources_used,
            )

            # Merge Revisor results into main pools
            all_tier_results.extend(revisor_results.get("additional_tier_results", []))
            github_results = github_results + revisor_results.get("additional_github", [])

            # Re-fetch content for new strong matches
            fetch_content_for_strong_matches(
                revisor_results.get("additional_tier_results", []))

            # Re-run Critic on combined pool
            critic_result = critic_evaluate(
                query=query,
                tier_results=all_tier_results,
                classification=classification,
                ideator_output=ideator_output,
                github_results=github_results,
                context7_results=context7_results,
                tier_c_knowledge=tier_c_knowledge,
            )
            reasoning["critic_result"] = critic_result
            log(f"Critic post-Revisor: {critic_result['action']} "
                f"(status={critic_result['score'].status})", "CRITIC")

        # Use Critic's decision for web search
        if critic_result["action"] == "revisor":
            # Critic still wants more after Revisor — force web search
            reasoning["web_search_needed"] = True
            reasoning["web_search_query"] = query
            reasoning["gaps_identified"].append(
                f"Critic FAIL after Revisor — forcing web search. Gaps: {critic_result['gaps']}")
    else:
        log("Critic: skipped (simple query)", "CRITIC")

    # Force web search if --force-web flag was passed
    if force_web and not reasoning["web_search_needed"]:
        reasoning["web_search_needed"] = True
        reasoning["web_search_query"] = query
        reasoning["gaps_identified"].append("Web search forced via --force-web flag")
        log("Web search forced via --force-web flag", "FORCE")

    # === Step 6: Web search through DLP gate (if still needed) ===
    web_results = []
    pre_blocked = False
    if reasoning["web_search_needed"]:
        web_query = reasoning["web_search_query"]

        # Pre-check: if results contain hard-block sensitivity flags, skip DLP entirely
        all_typed_chunks = []
        for _, db_results in all_tier_results:
            for db_result in db_results:
                all_typed_chunks.extend(db_result.get("typed_chunks", []))
        hard_block_flags = {SensitivityFlag.PII, SensitivityFlag.AUTH_SECRET, SensitivityFlag.FINANCIAL}
        flagged_chunks = [c for c in all_typed_chunks if hard_block_flags & set(c.sensitivity_flags)]
        if flagged_chunks:
            flag_names = set()
            for c in flagged_chunks:
                flag_names.update(f.value for f in c.sensitivity_flags if f in hard_block_flags)
            log(f"Pre-DLP block: hard sensitivity flags in results: {flag_names} — skipping web search", "DLP")
            reasoning["gaps_identified"].append(f"Web search blocked by pre-DLP flag check: {flag_names}")
            pre_blocked = True

        # Retry loop with Protocol Agent (only if not pre-blocked)
        attempt = 0
        authorized = False
        final_query = web_query
        attempt_history = []

        while attempt < MAX_RETRY_ATTEMPTS and not authorized and not pre_blocked:
            attempt += 1
            log(f"Authorization attempt {attempt}/{MAX_RETRY_ATTEMPTS}", "DLP")

            auth_response = submit_to_protocol_agent(final_query)

            if auth_response.get("authorized"):
                authorized = True
                final_query = auth_response.get("prompt", final_query)
                log("Protocol Agent authorized", "DLP")
            else:
                critique = auth_response.get("critique", "No critique provided")
                flags = auth_response.get("flags_found", [])
                log(f"Protocol Agent denied - Flags: {flags}", "DLP")
                log(f"Critique: {critique}", "DLP")

                attempt_history.append({
                    "attempt": attempt,
                    "query_submitted": final_query,
                    "flags": flags,
                    "critique": critique
                })

                if attempt < MAX_RETRY_ATTEMPTS:
                    final_query = retry_with_protocol_agent(final_query, critique, flags, attempt)
                    if "cannot search" in final_query.lower():
                        log("Fatal: Cannot sanitize query safely", "ERROR")
                        break

        # Execute web search if authorized
        if authorized:
            web_results = execute_web_search(final_query)
        else:
            log(f"Web search PERMANENTLY BLOCKED after {attempt} attempts", "ERROR")
            all_flags = list(set(
                flag for a in attempt_history for flag in a["flags"]
            ))
            print(f"\n{'='*60}")
            print("DLP GATE: QUERY PERMANENTLY BLOCKED")
            print(f"{'='*60}")
            print(f"Original query: {web_query}")
            print(f"Attempts: {attempt}/{MAX_RETRY_ATTEMPTS}")
            print(f"\nAll flags encountered: {', '.join(all_flags)}")
            print(f"\nAttempt history:")
            for ah in attempt_history:
                print(f"  #{ah['attempt']}: flags={ah['flags']}, critique={ah['critique'][:100]}")
            print(f"\nRecommendation: Reformulate your query to remove sensitive content, or search manually.")
            print(f"{'='*60}\n")
            reasoning["dlp_failure"] = {
                "status": "dlp_denied",
                "original_query": web_query,
                "total_attempts": attempt,
                "attempt_history": attempt_history,
                "all_flags_encountered": all_flags
            }

    # === Step 7: Synthesize and return results ===
    response = synthesize_results(
        all_tier_results, web_results, reasoning,
        github_results=github_results,
        context7_results=context7_results,
        tier_c_knowledge=tier_c_knowledge,
        tier_c_context=tier_c_context
    )

    # === Step 8: Output formatted results ===
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}\n")

    # Indexed results
    if response["indexed_results"]:
        print(f"INDEXED RESULTS ({len(response['indexed_results'])} chunks found):\n")
        for i, result in enumerate(response["indexed_results"][:10], 1):
            print(f"{i}. [{result['source_db']}] {result['heading'] or result['filename']}")
            print(f"   Score: {result['score']:.3f} | Chunk: {result['chunk_id']}")
            print(f"   Preview: {result['content_preview']}")
            print()
    else:
        print("INDEXED RESULTS: None found\n")

    # Context results (Tier C — from conversations)
    if response["context_results"]:
        knowledge_ctx = [c for c in response["context_results"] if c["confidence_weight"] > 0]
        conversation_ctx = [c for c in response["context_results"] if c["confidence_weight"] == 0]

        print(f"CONTEXT (from conversations — {len(response['context_results'])} chunks):\n")

        if knowledge_ctx:
            print(f"  Knowledge ({len(knowledge_ctx)} chunks counted toward confidence):")
            for c in knowledge_ctx[:5]:
                print(f"    [{c['epistemic_class']}] {c['heading'] or c['chunk_id']}")
                print(f"      Score: {c['score']:.3f} | Weight: {c['confidence_weight']}")
                print(f"      {c['content_preview'][:100]}")
            print()

        if conversation_ctx:
            print(f"  Conversational ({len(conversation_ctx)} chunks excluded from confidence):")
            for c in conversation_ctx[:3]:
                print(f"    [{c['epistemic_class']}] {c['heading'] or c['chunk_id']}")
                print(f"      {c['content_preview'][:80]}")
            if len(conversation_ctx) > 3:
                print(f"    ... and {len(conversation_ctx) - 3} more")
            print()

    # GitHub results
    if github_results:
        repos = [r for r in github_results if r["type"] == "repo"]
        releases = [r for r in github_results if r["type"] == "release"]
        issues = [r for r in github_results if r["type"] == "issue"]

        print(f"GITHUB RESULTS ({len(github_results)} total):\n")

        if repos:
            print(f"  Repositories ({len(repos)}):")
            for r in repos:
                stars = r.get('stars', 0)
                print(f"    - {r['name']} ({stars} stars)")
                print(f"      {r.get('description', 'No description')[:80]}")
                print(f"      {r['url']}")
            print()

        if releases:
            print(f"  Releases ({len(releases)}):")
            for r in releases:
                latest = " [LATEST]" if r.get("latest") else ""
                print(f"    - {r['tag']} {r.get('name', '')}{latest}")
                print(f"      Published: {r.get('published', 'unknown')[:10]}")
            print()

        if issues:
            print(f"  Issues ({len(issues)}):")
            for r in issues:
                print(f"    - [{r.get('state', '?')}] {r['title'][:70]}")
                print(f"      {r.get('repo', '')} | {r['url']}")
            print()

    elif classification["github"]:
        print("GITHUB RESULTS: Search returned no results\n")

    # Context7 results
    if context7_results:
        print(f"CONTEXT7 RESULTS ({len(context7_results)} entries):\n")
        for c7 in context7_results:
            if c7.get("type") == "docs":
                print(f"  Library: {c7.get('library_id', 'unknown')}")
                content = c7.get("content", "")
                for line in content[:500].split('\n'):
                    print(f"    {line}")
                if len(content) > 500:
                    print(f"    ... ({len(content)} chars total)")
            elif c7.get("type") == "resolve":
                print(f"  Resolve output (no docs retrieved):")
                content = c7.get("content", "")
                for line in content[:300].split('\n'):
                    print(f"    {line}")
            print()
    elif classification["context7"]:
        print("CONTEXT7 RESULTS: No matching library docs found\n")

    # Web results
    if web_results:
        print(f"WEB RESULTS ({len(web_results)} results):\n")
        for i, result in enumerate(web_results[:5], 1):
            title = result.get("title", "No title")[:80]
            url = result.get("url", "No URL")[:60]
            desc = result.get("description", "No description")[:100]
            print(f"{i}. {title}")
            print(f"   URL: {url}")
            print(f"   {desc}")
            print()
    elif reasoning["web_search_needed"]:
        print("WEB RESULTS: Not executed (blocked by DLP or no authorization)\n")
    else:
        print("WEB RESULTS: Not needed (sufficient context from other sources)\n")

    # Reasoning summary
    print(f"{'='*60}")
    print("REASONING SUMMARY")
    print(f"{'='*60}")
    print(f"Classification: GitHub={'yes' if classification['github'] else 'no'}, "
          f"Context7={'yes' if classification['context7'] else 'no'}")
    print(f"Total indexed chunks: {reasoning['total_chunks']}")
    print(f"Strong matches (>= {STRONG_THRESHOLD}): {reasoning['strong_matches']}")
    print(f"Moderate matches (>= {MODERATE_THRESHOLD}): {reasoning['moderate_matches']}")
    tc_stats = reasoning.get("tier_c_stats", {})
    if tc_stats.get("total", 0) > 0:
        print(f"Tier C: {tc_stats['total']} total "
              f"(factual={tc_stats.get('factual',0)}, research={tc_stats.get('research',0)}, "
              f"decision={tc_stats.get('decision',0)}, procedural={tc_stats.get('procedural',0)}, "
              f"conversational={tc_stats.get('conversational',0)}, echo={tc_stats.get('echo',0)})")
    if reasoning.get("auto_verify"):
        print("AUTO-VERIFY: High discussion volume, low external validation — web search forced")
    print(f"GitHub results: {reasoning['github_results_count']}")
    print(f"Context7 results: {reasoning['context7_results_count']}")
    print(f"Confidence: {reasoning['confidence'].upper()}")
    print(f"Web search needed: {'Yes' if reasoning['web_search_needed'] else 'No'}")
    if force_web:
        print("Force web: Yes (--force-web flag)")
    print(f"Gaps identified: {', '.join(reasoning['gaps_identified'])}")
    print(f"\nSources: {', '.join(list(set(response['sources']))[:10])}")
    print(f"\n{'='*60}\n")

    # Return JSON for programmatic use
    print("\n--- JSON OUTPUT ---")
    print(json.dumps(response, indent=2))

    # Archive web results for future local retrieval (fire-and-forget)
    if web_results:
        archive_web_results(web_results)


if __name__ == "__main__":
    main()
