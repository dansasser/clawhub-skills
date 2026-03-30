---
name: sphinx-rag
description: Governed RAG search pipeline with multi-dimensional scoring, query expansion, and answer completeness verification. Never returns confidently wrong answers.
version: 1.0.0
metadata:
  openclaw:
    requires:
      env:
        - OLLAMA_URL
        - CLAUDE_PROXY_URL
      bins:
        - python3
        - gh
    primaryEnv: CLAUDE_PROXY_URL
  dependencies:
    - doc-index
  tags:
    - search
    - rag
    - scoring
    - governed-cognition
    - critic
    - sim-one
    - knowledge-retrieval
---

# sphinx-rag — Governed Search Pipeline

A multi-stage RAG pipeline that verifies its own answers before returning them. Built on the [SIM-ONE Framework](https://github.com/dansasser/SIM-ONE)'s governed cognition patterns.

## The Problem

Standard RAG finds chunks that are *similar* to your query. It counts how many it found and calls that "confidence." But similarity is not completeness:

- "What are the five agents in SIM-ONE?" returns 50 chunks about SIM-ONE → "high confidence"
- None of those chunks list all five agents → wrong answer returned confidently

**Volume is not completeness. This skill fixes that.**

## How It Works

Five pipeline stages, modeled on SIM-ONE's agent architecture:

### 1. VVP — Query Validation

Classifies your query before searching:
- **Simple** ("What's Jon's email?") → fast path, skip scoring
- **Standard** ("What are the five agents?") → full pipeline with scoring
- **Deep** ("Compare SIM-ONE to other frameworks") → full pipeline, strict thresholds

Routes to appropriate sources based on query content. No LLM needed — pure pattern matching.

### 2. Ideator — Query Expansion

Generates 3-5 alternative search queries from different angles. A single query can miss results that a rephrased version would find.

Example:
```
Input:  "What are the five agents in the SIM-ONE Framework?"
Output: [
  "SIM-ONE Framework agents",
  "SIM-ONE multi-agent architecture cognitive_core protocols",
  "SIM-ONE Framework agent roles responsibilities"
]
```

Also extracts key entities and detects expected counts ("five agents" → expected_count=5).

### 3. Executor — Parallel Multi-Source Search

Fires all routed sources simultaneously:
- **doc-index** — your local knowledge bases (tiered by priority)
- **GitHub** — repos, releases, issues (via `gh` CLI)
- **Context7** — library and framework documentation
- **Web** — Brave Search (DLP-gated, only fires when needed)

### 4. Critic — Multi-Dimensional Scoring

This is the core innovation. Scores results on four independent dimensions:

| Dimension | Weight | Signal |
|-----------|--------|--------|
| **Relevance** | 30% | 60% neural embedding similarity + 40% entity matching |
| **Completeness** | 30% | If query asks for N items, how many found? |
| **Source Authority** | 25% | Official docs > verified index > chat history > web |
| **Consistency** | 15% | Do results from different sources agree? |

**Per-dimension minimums** — a result can't pass by scoring 95% on relevance while completeness is 30%. Every dimension must meet its minimum threshold.

| Threshold | Pass | Conditional | Per-dimension min |
|-----------|------|-------------|-------------------|
| Moderate | 70% | 55% | 50% |
| Strict | 85% | 70% | 65% |

The deterministic scorer runs first (fast, no LLM). If results are borderline, an LLM evaluator (Claude Opus) provides judgment. Deterministic score is the primary gate — the LLM is advisory.

### 5. Revisor — Gap-Targeted Follow-Up

If the Critic identifies gaps ("found 3 of 5 agents"), the Revisor searches specifically for what's missing using different sources and query angles. Then the Critic re-scores the combined results.

Max 2 passes. No infinite loops.

### Non-Existence Guard

The pipeline **never** says "X doesn't exist" or "X does NOT have Y." If something isn't found, it says:

> "NOT FOUND in searched sources. This does not mean the information does not exist."

Absence of evidence is not evidence of absence.

## Setup

### Prerequisites

- Python 3.10+
- [doc-index](../doc-index/) skill installed (provides the knowledge base)
- [Ollama](https://ollama.com) running with a model for embeddings
- Claude API access (via proxy) for query expansion (Sonnet) and answer evaluation (Opus)
- GitHub CLI (`gh`) for GitHub search

### Install

```bash
openclaw skills install doc-index    # dependency
openclaw skills install sphinx-rag
```

### Configure

| Variable | Default | What |
|----------|---------|------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama for Tier C reasoning gate |
| `CLAUDE_PROXY_URL` | `http://localhost:3456/v1/chat/completions` | Claude API for Ideator + Critic |

## Usage

The skill is designed to be called via `exec` from an agent:

```bash
python3 scripts/rag_orchestrator.py "What are the five agents in the SIM-ONE Framework?"
```

With forced web search:
```bash
python3 scripts/rag_orchestrator.py --force-web "latest OpenClaw release notes"
```

### Output

Returns structured results with:
- Ranked indexed results with scores and content previews
- Context results from conversational sources (with epistemic classification)
- GitHub results (repos, releases, issues)
- Context7 library documentation
- Web results (if DLP-authorized)
- Full scoring breakdown (relevance, completeness, authority, consistency)
- Gaps identified (if any)

## Scoring Model

The scoring is adapted from the [SIM-ONE Framework](https://github.com/dansasser/SIM-ONE)'s Five Laws of Cognitive Governance. Each law maps to a search dimension:

| SIM-ONE Law | Search Dimension | Principle |
|-------------|-----------------|-----------|
| Architectural Intelligence | Relevance | Intelligence from coordination of multiple signals, not brute similarity |
| Cognitive Governance | Completeness | Every part of the query must be governed by a result |
| Truth Foundation | Source Authority | Ground results in verified, authoritative sources |
| Deterministic Reliability | Consistency | Results should be consistent across sources |

The formula follows the SIM-ONE evaluator pattern:
```
base_score = 50 + (positive_signals * weight) - (negative_signals * penalty)
```

Clamped 0-100 per dimension, weighted aggregate for overall score, pass/conditional/fail with per-dimension minimums.

## File Structure

```
sphinx-rag/
├── SKILL.md                    # This file
└── scripts/
    ├── rag_orchestrator.py     # Main pipeline (VVP, Ideator, Executor, Critic, Revisor)
    ├── search_scoring.py       # Deterministic 4-dimension scoring module
    ├── models.py               # Data models for search results
    └── dlp_scanner.py          # DLP gate for web search authorization
```

## Built By

[Dan Sasser](https://dansasser.me) / [Gorombo](https://gorombo.com) — derived from the production search pipeline powering Gorombo's governed cognition platform. The scoring model is a direct application of the [SIM-ONE Framework](https://simoneframework.org/)'s Five Laws to information retrieval.
