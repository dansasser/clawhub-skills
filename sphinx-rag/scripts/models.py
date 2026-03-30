"""
models.py — Pydantic models for the RAG pipeline.
Typed data from search results through to final output.
"""

import re
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, computed_field


# === Enums ===

class Tier(str, Enum):
    TIER_0 = "tier_0"   # saved-memories, tasks, archive, protocols
    TIER_C = "tier_c"   # chat-sessions, chat-history
    TIER_2 = "tier_2"   # longevity, clients, contacts, leads, personas
    TIER_3 = "tier_3"   # tools, governance-design, bugs, etc.
    WEB = "web"         # web search results


class EpistemicClass(str, Enum):
    FACTUAL = "factual"
    RESEARCH = "research"
    DECISION = "decision"
    PROCEDURAL = "procedural"
    CONVERSATIONAL = "conversational"
    ECHO = "echo"


class SensitivityFlag(str, Enum):
    PII = "pii"
    FINANCIAL = "financial"
    CLIENT_DATA = "client_data"
    INTERNAL_INFRA = "internal_infra"
    GOVERNANCE = "governance"
    AUTH_SECRET = "auth_secret"


# === Tier mapping ===

TIER_MAP = {
    "saved-memories": Tier.TIER_0,
    "tasks": Tier.TIER_0,
    "archive": Tier.TIER_0,
    "protocols": Tier.TIER_0,
    "chat-sessions": Tier.TIER_C,
    "chat-history": Tier.TIER_C,
    "longevity": Tier.TIER_2,
    "clients": Tier.TIER_2,
    "contacts": Tier.TIER_2,
    "leads": Tier.TIER_2,
    "personas": Tier.TIER_2,
}
# Everything else defaults to TIER_3


# === Content type to epistemic class mapping ===

CONTENT_TYPE_EPISTEMIC = {
    # Factual
    "technical_architecture": EpistemicClass.FACTUAL,
    "data_architecture": EpistemicClass.FACTUAL,
    "compliance": EpistemicClass.FACTUAL,
    "security": EpistemicClass.FACTUAL,
    "executive_summary": EpistemicClass.FACTUAL,
    "pricing": EpistemicClass.FACTUAL,
    "timeline": EpistemicClass.FACTUAL,
    "team_structure": EpistemicClass.FACTUAL,
    "integration": EpistemicClass.FACTUAL,
    # Research / Decision
    "meeting_prep": EpistemicClass.DECISION,
    "sales_strategy": EpistemicClass.DECISION,
    "questions": EpistemicClass.RESEARCH,
    "cv_snippet": EpistemicClass.RESEARCH,
    # Procedural
    "talk_track": EpistemicClass.PROCEDURAL,
    "template": EpistemicClass.PROCEDURAL,
    # Conversational (default for chat-sessions)
    "general": EpistemicClass.CONVERSATIONAL,
}


# === Sensitivity patterns ===

PII_PATTERNS = [
    re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),           # SSN
    re.compile(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b'),  # Credit card
    re.compile(r'\b[A-Z]{2}\d{6,8}\b'),              # Passport/license
]

INFRA_PATTERNS = [
    re.compile(r'\b192\.168\.\d+\.\d+\b'),
    re.compile(r'\b10\.\d+\.\d+\.\d+\b'),
    re.compile(r'\b172\.(1[6-9]|2\d|3[01])\.\d+\.\d+\b'),
    re.compile(r'localhost'),
]

AUTH_PATTERNS = [
    re.compile(r'(api[_-]?key|token|password|secret)[=:]\s*\S+', re.IGNORECASE),
    re.compile(r'Bearer\s+\S+'),
    re.compile(r'-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----'),
]


# === Chunk Model ===

class SearchChunk(BaseModel):
    """A single search result chunk with full metadata."""
    chunk_id: int
    heading: str = ""
    filename: str = ""
    content_type: str = "general"
    score: float = 0.0
    source_db: str = ""
    content: str = ""  # fetched separately for strong matches

    # Derived fields (set by classify())
    source_tier: Tier = Tier.TIER_3
    epistemic_class: EpistemicClass = EpistemicClass.CONVERSATIONAL
    confidence_weight: float = 0.0
    sensitivity_flags: List[SensitivityFlag] = Field(default_factory=list)

    def classify(self) -> "SearchChunk":
        """Classify this chunk by metadata. No LLM needed."""
        # Set tier
        self.source_tier = TIER_MAP.get(self.source_db, Tier.TIER_3)

        # Set epistemic class from content_type
        if self.source_tier == Tier.TIER_C:
            # Chat chunks: classify by content_type
            self.epistemic_class = CONTENT_TYPE_EPISTEMIC.get(
                self.content_type, EpistemicClass.CONVERSATIONAL
            )
        else:
            # Non-chat chunks: tier determines class
            self.epistemic_class = CONTENT_TYPE_EPISTEMIC.get(
                self.content_type, EpistemicClass.FACTUAL
            )

        # Set confidence weight from tier + class
        weight_map = {
            (Tier.TIER_0, EpistemicClass.FACTUAL): 1.0,
            (Tier.TIER_0, EpistemicClass.DECISION): 1.0,
            (Tier.TIER_0, EpistemicClass.PROCEDURAL): 0.9,
            (Tier.TIER_0, EpistemicClass.RESEARCH): 0.9,
            (Tier.TIER_2, EpistemicClass.FACTUAL): 0.9,
            (Tier.TIER_2, EpistemicClass.DECISION): 0.8,
            (Tier.TIER_2, EpistemicClass.RESEARCH): 0.8,
            (Tier.TIER_3, EpistemicClass.FACTUAL): 0.8,
            (Tier.TIER_3, EpistemicClass.PROCEDURAL): 0.7,
            (Tier.TIER_C, EpistemicClass.FACTUAL): 0.7,
            (Tier.TIER_C, EpistemicClass.DECISION): 0.7,
            (Tier.TIER_C, EpistemicClass.RESEARCH): 0.6,
            (Tier.TIER_C, EpistemicClass.PROCEDURAL): 0.5,
            (Tier.TIER_C, EpistemicClass.CONVERSATIONAL): 0.0,
            (Tier.TIER_C, EpistemicClass.ECHO): 0.0,
        }
        self.confidence_weight = weight_map.get(
            (self.source_tier, self.epistemic_class), 0.5
        )

        # Scan for sensitivity flags
        self._scan_sensitivity()

        return self

    def _scan_sensitivity(self):
        """Tag sensitivity from metadata and content patterns."""
        self.sensitivity_flags = []
        text = f"{self.heading} {self.content}"

        # Source-based flags
        if self.source_db == "protocols":
            self.sensitivity_flags.append(SensitivityFlag.GOVERNANCE)
        if self.source_db in ("clients", "contacts", "leads"):
            self.sensitivity_flags.append(SensitivityFlag.CLIENT_DATA)
        if self.content_type == "pricing":
            self.sensitivity_flags.append(SensitivityFlag.FINANCIAL)

        # Pattern-based flags
        for pat in PII_PATTERNS:
            if pat.search(text):
                self.sensitivity_flags.append(SensitivityFlag.PII)
                break
        for pat in INFRA_PATTERNS:
            if pat.search(text):
                self.sensitivity_flags.append(SensitivityFlag.INTERNAL_INFRA)
                break
        for pat in AUTH_PATTERNS:
            if pat.search(text):
                self.sensitivity_flags.append(SensitivityFlag.AUTH_SECRET)
                break

    @property
    def is_strong(self) -> bool:
        """Strong match: high score + actual content + positive weight."""
        return (self.score >= 0.75
                and bool(self.content.strip())
                and self.confidence_weight > 0)

    @property
    def is_moderate(self) -> bool:
        return 0.60 <= self.score < 0.75

    @property
    def has_sensitivity(self) -> bool:
        return len(self.sensitivity_flags) > 0

    @property
    def content_preview(self) -> str:
        if self.content.strip():
            return self.content[:200] + "..."
        return self.heading or "(no content)"


# === Helper to convert mcporter response ===

def parse_search_results(mcporter_response: dict, source_db: str) -> List[SearchChunk]:
    """Convert raw mcporter doc-index.search response to typed chunks."""
    chunks = []
    results = mcporter_response.get("results", [])
    if isinstance(mcporter_response, list):
        results = mcporter_response

    for raw in results:
        chunk = SearchChunk(
            chunk_id=raw.get("chunk_id", 0),
            heading=raw.get("heading", ""),
            filename=raw.get("filename", ""),
            content_type=raw.get("content_type", "general"),
            score=raw.get("score", 0.0),
            source_db=source_db,
        ).classify()
        chunks.append(chunk)

    return chunks
