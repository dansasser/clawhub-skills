# Gorombo ClawHub Skills

Production-grade search and knowledge management skills for OpenClaw agents, built on the [SIM-ONE Framework](https://github.com/dansasser/SIM-ONE)'s governed cognition architecture.

## Skills

### [doc-index](./doc-index/) — Semantic Document Index

A self-contained MCP server that gives your agent a searchable knowledge base. Drop markdown files in, get semantic search out.

- Automatic chunking, embedding, and indexing of `.md` and `.txt` files
- Semantic search powered by [nomic-embed-text](https://ollama.com/library/nomic-embed-text) embeddings
- File watcher auto-indexes new documents as they're dropped in
- LLM-powered metadata extraction (entities, topics, content types)
- Cross-reference detection between documents
- Create unlimited databases for different knowledge domains
- Zero configuration — works out of the box with Ollama

```bash
openclaw skills install doc-index
```

### [sphinx-rag](./sphinx-rag/) — Governed Search Pipeline

A multi-stage RAG pipeline that doesn't just find content — it checks whether the content actually answers your question. Inspired by the [SIM-ONE Framework](https://simoneframework.org/)'s Critic/Verifier pattern.

**The problem it solves:** Standard RAG returns chunks that match your query by embedding similarity. 50 chunks about "SIM-ONE" score high on a SIM-ONE query — but none of them might answer "what are the five agents?" Your agent confidently returns a wrong answer because the retrieval system confused *volume* with *completeness*.

**How it works:**

```
Query Expansion (Ideator) — multiple search angles, not just one query
    |
Parallel Multi-Source Search (Executor) — doc-index + GitHub + Context7 + web
    |
Multi-Dimensional Scoring (Critic) — relevance, completeness, authority, consistency
    |
Gap-Targeted Follow-Up (Revisor) — searches specifically for what's missing
    |
Non-Existence Guard — never says "doesn't exist", says "not found"
```

**Scoring model:**

| Dimension | Weight | What it measures |
|-----------|--------|-----------------|
| Relevance | 30% | Blended neural embedding similarity + entity matching |
| Completeness | 30% | If you asked for 5 things, did it find all 5? |
| Source Authority | 25% | Official docs > verified index > chat history > web |
| Consistency | 15% | Do results from different sources agree? |

Pass/fail thresholds with per-dimension minimums — a result can't pass just by scoring high on one dimension while missing another entirely.

```bash
openclaw skills install sphinx-rag
```

**Requires:** [doc-index](#doc-index--semantic-document-index) skill installed

## Architecture

Both skills are built from production systems running 24/7 at [Gorombo](https://gorombo.com). The scoring model is derived from the [SIM-ONE Framework](https://github.com/dansasser/SIM-ONE)'s Five Laws of Cognitive Governance — the same weighted, multi-dimensional compliance scoring used in SIM-ONE's governed cognition pipeline.

```
                    Your Agent (Ollie, or any OpenClaw agent)
                         |
                    sphinx-rag (search skill)
                    /    |    \       \
            doc-index  GitHub  Context7  Web (DLP-gated)
               |
        Your Knowledge Base
        (markdown files organized into databases)
```

## Quick Start

### 1. Install both skills

```bash
openclaw skills install doc-index
openclaw skills install sphinx-rag
```

### 2. Create a knowledge base

```bash
# Create a database
mcporter call doc-index.create_database name="my-docs" description="My project docs"

# Drop files in (watcher auto-indexes)
cp my-document.md ~/.openclaw/workspace/doc-indexes/my-docs/drop/
```

### 3. Search

Your agent now has governed search. Ask it anything about your indexed content — the Critic stage ensures the answer is complete before returning it.

## Requirements

| Dependency | Required By | Purpose |
|-----------|-------------|---------|
| Python 3.10+ | Both | Runtime |
| [Ollama](https://ollama.com) | doc-index | Embeddings (nomic-embed-text) + metadata tagging |
| Claude API proxy | sphinx-rag | Query expansion (Sonnet) + answer evaluation (Opus) |

## Who Built This

[Dan Sasser](https://dansasser.me) — creator of the [SIM-ONE Framework](https://simoneframework.org/), CEO of [Gorombo](https://gorombo.com). These skills power the knowledge systems behind Gorombo's governed cognition platform.

## License

MIT
