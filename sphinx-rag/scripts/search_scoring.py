"""
search_scoring.py — Deterministic search result scoring for Sphinx RAG pipeline.

Modeled on SIM-ONE Five Laws Evaluator architecture:
- Pattern-based scoring per dimension (no LLM needed)
- Per-dimension scores with weighted aggregate
- Pass/conditional/fail with configurable strictness
- Per-dimension minimums — any ONE dimension below minimum triggers failure

Scoring dimensions (adapted from Five Laws):
- Relevance (30%) — do results contain the query's key entities?
- Completeness (30%) — if query asks for N items, how many are present?
- Source Authority (25%) — are results from authoritative sources?
- Consistency (15%) — do results from different sources agree?

Thresholds from SIM-ONE source code (five_laws_evaluator.py lines 103-120):
- Moderate: pass=70, conditional=55, per-dimension minimum=50
- Strict: pass=85, conditional=70, per-dimension minimum=65

Prototype and threshold tuning documented in:
  /opt/ai/plans/sphinx-overhaul/research/search-scoring-prototype.ipynb
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# === Configuration ===

DIMENSION_WEIGHTS: dict[str, float] = {
    "relevance": 0.30,
    "completeness": 0.30,
    "authority": 0.25,
    "consistency": 0.15,
}

THRESHOLDS: dict[str, dict[str, int]] = {
    "moderate": {"pass": 70, "conditional": 55, "minimum": 50},
    "strict":   {"pass": 85, "conditional": 70, "minimum": 65},
}

SOURCE_AUTHORITY_SCORES: dict[str, int] = {
    "tier_0": 90,
    "github_official": 85,
    "context7": 80,
    "tier_c_knowledge": 70,
    "web": 60,
    "tier_c_conversational": 40,
}


# === Data Classes ===

@dataclass
class SearchResult:
    """A single search result from any source."""
    content: str
    source: str        # key into SOURCE_AUTHORITY_SCORES
    score: float = 0.0  # cosine similarity score from doc-index


@dataclass
class SearchScore:
    """Complete scoring output from the Critic's deterministic layer."""
    relevance: float
    completeness: float
    authority: float
    consistency: float
    overall: float
    status: str            # PASS, CONDITIONAL, FAIL
    threshold_level: str   # moderate, strict
    violations: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        """Compact dict for logging and LLM prompt injection."""
        return {
            k: round(getattr(self, k), 1) if isinstance(getattr(self, k), float) else getattr(self, k)
            for k in ["relevance", "completeness", "authority", "consistency",
                       "overall", "status", "threshold_level", "violations", "gaps"]
        }


# === Helpers ===

def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


# === Scorer ===

class SearchScorer:
    """Deterministic multi-dimensional search result scorer.

    Formula per dimension: base_score = 50 + (positive * 15) - (negative * 20), clamped 0-100
    Status: PASS (overall >= pass AND all >= min), CONDITIONAL (overall >= cond), FAIL

    Usage:
        scorer = SearchScorer(threshold_level="strict")
        result = scorer.score(
            query="What are the five agents in SIM-ONE?",
            entities=["SIM-ONE", "five agents", "Framework"],
            expected_count=5,
            results=[SearchResult(content="...", source="tier_0"), ...],
            expected_items=["Ideator", "Drafter", "Critic", "Revisor", "VVP"],
        )
        print(result.status)  # PASS, CONDITIONAL, or FAIL
    """

    def __init__(self, threshold_level: str = "moderate", weights: dict[str, float] | None = None):
        if threshold_level not in THRESHOLDS:
            raise ValueError(f"Unknown threshold level: {threshold_level}")
        self.threshold_level = threshold_level
        self.thresholds = THRESHOLDS[threshold_level]
        self.weights = weights or dict(DIMENSION_WEIGHTS)

    def score(
        self,
        query: str,
        entities: list[str],
        expected_count: int | None,
        results: list[SearchResult],
        expected_items: list[str] | None = None,
    ) -> SearchScore:
        """Score search results across all 4 dimensions.

        Args:
            query: Original search query
            entities: Key entities extracted from query (proper nouns, terms)
            expected_count: How many items the query asks for (None if not a count query)
            results: Combined search results from all sources
            expected_items: Specific item names to look for (e.g., agent names). Separate
                           from entities — entities are query terms, expected_items are
                           the things being counted.
        """
        rel = self._score_relevance(entities, results)
        comp = self._score_completeness(entities, expected_count, results, expected_items)
        auth = self._score_authority(results)
        con = self._score_consistency(results)

        overall = (
            rel * self.weights["relevance"]
            + comp * self.weights["completeness"]
            + auth * self.weights["authority"]
            + con * self.weights["consistency"]
        )

        dims = {
            "relevance": rel,
            "completeness": comp,
            "authority": auth,
            "consistency": con,
        }

        # Check per-dimension minimums
        violations = []
        minimum = self.thresholds["minimum"]
        for name, val in dims.items():
            if val < minimum:
                violations.append(f"{name.title()} below minimum: {val:.1f}% < {minimum}%")

        # Check completeness gaps
        gaps = []
        if expected_count is not None:
            found = self._count_items(expected_count, results, expected_items)
            if found < expected_count:
                gaps.append(f"Expected {expected_count} items, found {found}")

        status = self._determine_status(overall, dims)

        return SearchScore(
            relevance=rel,
            completeness=comp,
            authority=auth,
            consistency=con,
            overall=overall,
            status=status,
            threshold_level=self.threshold_level,
            violations=violations,
            gaps=gaps,
        )

    def _score_relevance(self, entities: list[str], results: list[SearchResult]) -> float:
        """Score: blend of embedding cosine similarity + entity matching.

        Two signals:
        - Embedding score: average cosine similarity from retrieval (neural relevance)
        - Entity match: do results contain the query's key entities (topical precision)

        Blend: 60% embedding + 40% entity. Uses the neural scores the retrieval
        already computed instead of throwing them away.
        """
        if not results:
            return 20.0

        # --- Signal 1: Embedding relevance (from retrieval cosine scores) ---
        scored_results = [r for r in results if r.score > 0]
        if scored_results:
            # Use top-10 scores to avoid dilution from low-scoring tail
            top_scores = sorted([r.score for r in scored_results], reverse=True)[:10]
            avg_cosine = sum(top_scores) / len(top_scores)
            # Map cosine 0.0-1.0 to score 0-100
            # Strong match (>0.75) → 85-100, moderate (0.6-0.75) → 60-85, weak (<0.6) → 0-60
            embedding_score = _clamp(avg_cosine * 120 - 10)
        else:
            embedding_score = 50.0  # no cosine scores available (external sources)

        # --- Signal 2: Entity matching (topical precision) ---
        if not entities:
            entity_score = 70.0 if len(results) >= 5 else 55.0
        else:
            combined = " ".join(r.content.lower() for r in results)
            combined_normalized = combined.replace("-", " ").replace("_", " ")
            matches = 0
            for e in entities:
                e_lower = e.lower()
                e_normalized = e_lower.replace("-", " ").replace("_", " ")
                if e_lower in combined or e_normalized in combined_normalized:
                    matches += 1
            misses = len(entities) - matches
            if len(entities) == 1:
                entity_score = _clamp(65.0 + matches * 20 - misses * 15)
            else:
                entity_score = _clamp(50.0 + matches * 15 - misses * 20)

        # --- Blend: 60% embedding (neural) + 40% entity (precision) ---
        return _clamp(embedding_score * 0.6 + entity_score * 0.4)

    def _score_completeness(
        self,
        entities: list[str],
        expected_count: int | None,
        results: list[SearchResult],
        expected_items: list[str] | None = None,
    ) -> float:
        """Score: if query asks for N items, how many are present?"""
        if expected_count and expected_count > 0:
            found = self._count_items(expected_count, results, expected_items)
            return _clamp(found / expected_count * 100)

        if not entities:
            return 70.0 if len(results) >= 3 else 50.0

        combined = " ".join(r.content.lower() for r in results)
        covered = sum(1 for e in entities if e.lower() in combined)
        return _clamp(covered / len(entities) * 100)

    def _score_authority(self, results: list[SearchResult]) -> float:
        """Score: weighted average of source authority tiers."""
        if not results:
            return 0.0
        return sum(
            SOURCE_AUTHORITY_SCORES.get(r.source, 50) for r in results
        ) / len(results)

    def _score_consistency(self, results: list[SearchResult]) -> float:
        """Score: do results from different sources agree on key entities?"""
        if not results:
            return 60.0

        # Group results by source
        groups: dict[str, list[str]] = {}
        for r in results:
            groups.setdefault(r.source, []).append(r.content)

        if len(groups) <= 1:
            return 70.0  # single source, no contradiction possible

        # Extract proper nouns from each source group
        def _extract_entities(texts: list[str]) -> set[str]:
            return set(re.findall(
                r'\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b',
                " ".join(texts),
            ))

        source_entities = {s: _extract_entities(t) for s, t in groups.items()}
        sources = list(source_entities.keys())

        agreements = 0
        contradictions = 0
        pairs_checked = 0

        for i in range(len(sources)):
            for j in range(i + 1, len(sources)):
                a = source_entities[sources[i]]
                b = source_entities[sources[j]]
                if not a or not b:
                    continue
                pairs_checked += 1
                overlap = len(a & b)
                union = a | b
                # Any shared entities = agreement. Jaccard is too strict for
                # search results where sources describe the same topic differently.
                if overlap >= 2:
                    agreements += 1
                elif overlap == 0 and len(a) > 5 and len(b) > 5:
                    contradictions += 1

        # Base score 65 — consistency is hard to prove in search, don't penalize
        # absence of evidence. Only penalize actual contradictions.
        if pairs_checked == 0:
            return 65.0
        return _clamp(65.0 + agreements * 5 - contradictions * 15)

    def _count_items(
        self,
        expected_count: int,
        results: list[SearchResult],
        expected_items: list[str] | None = None,
    ) -> int:
        """Count how many expected items are present in results."""
        combined = " ".join(r.content for r in results)

        if expected_items:
            return sum(1 for item in expected_items if item.lower() in combined.lower())

        # Fallback: extract capitalized terms that look like agent/protocol names
        terms = set(re.findall(r'\b[A-Z][a-z]+(?:Protocol|Agent|or|er)\b', combined))
        terms -= {"The", "This", "Each", "Other", "Where", "When", "What", "After"}
        return min(len(terms), expected_count)

    def _determine_status(self, overall: float, dims: dict[str, float]) -> str:
        """Determine PASS/CONDITIONAL/FAIL status."""
        p = self.thresholds["pass"]
        c = self.thresholds["conditional"]
        m = self.thresholds["minimum"]

        if overall >= p and all(v >= m for v in dims.values()):
            return "PASS"
        if overall >= c:
            return "CONDITIONAL"
        return "FAIL"
