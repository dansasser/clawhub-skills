---
name: doc-index
description: Self-contained semantic document index with auto-indexing file watcher. Drop markdown files in, get semantic search out.
version: 1.0.0
metadata:
  openclaw:
    requires:
      env:
        - OLLAMA_URL
      bins:
        - python3
    primaryEnv: OLLAMA_URL
  tags:
    - search
    - rag
    - knowledge-base
    - semantic-search
    - embeddings
    - document-index
---

# doc-index — Semantic Document Index

A self-contained MCP server that gives your OpenClaw agent a searchable, auto-indexing knowledge base.

## What It Does

- **Semantic search** across your markdown and text files using [nomic-embed-text](https://ollama.com/library/nomic-embed-text) embeddings
- **Auto-indexing** — drop a `.md` or `.txt` file into a `drop/` folder, the watcher picks it up, chunks it, embeds it, and moves it to `indexed/`
- **Multiple databases** — create separate knowledge domains (e.g., `projects`, `contacts`, `research`)
- **LLM-powered metadata** — automatically extracts entities, topics, content types, and action items from each chunk
- **Cross-references** — detects relationships between documents across your knowledge base

## Setup

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running with `nomic-embed-text` model pulled:

```bash
ollama pull nomic-embed-text
```

### 2. Install

```bash
openclaw skills install doc-index
```

### 3. Configure (optional)

Environment variables (all have sensible defaults):

| Variable | Default | What |
|----------|---------|------|
| `DOC_INDEXES_ROOT` | `~/.openclaw/workspace/doc-indexes` | Where databases live |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `MAX_CHUNK_CHARS` | `2000` | Max characters per chunk |

## Usage

### Create a database

```
mcporter call doc-index.create_database name="my-project" description="Project documentation"
```

### Add documents

Drop files into the database's `drop/` folder:

```bash
cp my-doc.md ~/.openclaw/workspace/doc-indexes/my-project/drop/
```

The watcher auto-indexes within seconds. Files are moved to `indexed/` when done.

### Search

```
mcporter call doc-index.search query="how does authentication work" db=my-project
```

Returns ranked results with cosine similarity scores, chunk IDs, and content previews.

### All Tools

| Tool | What |
|------|------|
| `search` | Semantic search across a database |
| `get_chunk` | Get full content of a specific chunk |
| `list_databases` | List all databases |
| `list_docs` | List documents in a database |
| `list_chunks` | List chunks for a document |
| `create_database` | Create a new database |
| `find_entity` | Find chunks mentioning a specific entity |
| `list_entities` | List all extracted entities |
| `list_topics` | List all extracted topics |
| `list_prices` | List price references found in documents |
| `list_actions` | List action items extracted from documents |
| `find_xrefs` | Find cross-references between chunks |
| `run_sql` | Run raw SQL against a database (advanced) |

## How It Works

```
You drop a file in drop/
    |
Watcher detects it
    |
File is split into chunks by markdown headings
    |
Each chunk is embedded via Ollama (nomic-embed-text)
    |
LLM extracts metadata (entities, topics, content type)
    |
Chunks + embeddings + metadata stored in SQLite
    |
Cross-references computed between new and existing chunks
    |
File moved from drop/ to indexed/
    |
Ready to search
```

## Database Structure

Each database is a folder:

```
doc-indexes/
└── my-project/
    ├── index.db       # SQLite database with chunks, embeddings, metadata
    ├── meta.json       # Database name and description
    ├── drop/           # Drop files here for indexing
    └── indexed/        # Indexed files are moved here
```

## Built By

[Dan Sasser](https://dansasser.me) / [Gorombo](https://gorombo.com) — part of the governed cognition platform powered by the [SIM-ONE Framework](https://simoneframework.org/).
