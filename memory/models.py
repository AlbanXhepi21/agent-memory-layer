from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class StorageStatus(str, Enum):
    CREATED = "created"
    UNCHANGED = "unchanged"
    UPDATED = "updated"
    UNCERTAIN = "uncertain"


class GuardTier(str, Enum):
    TIER_1 = "tier-1"
    TIER_2 = "tier-2"
    TIER_3 = "tier-3"
    ALL_PASSED = "all_passed"


class Intent(str, Enum):
    NONE = "none"
    PURGE = "purge"
    PURGE_ALL = "purge_all"


@dataclass
class Turn:
    role: Role
    content: str
    turn_index: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class Fact:
    """A single stable fact extracted from conversation and validated against the allowlist."""

    category: str
    value: str
    confidence: float  # 0.0 – 1.0
    source_turn: int
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1
    fact_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict:
        return {
            "fact_id": self.fact_id,
            "category": self.category,
            "value": self.value,
            "confidence": self.confidence,
            "source_turn": self.source_turn,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Fact:
        return cls(
            fact_id=d["fact_id"],
            category=d["category"],
            value=d["value"],
            confidence=d["confidence"],
            source_turn=d["source_turn"],
            created_at=datetime.fromisoformat(d["created_at"]),
            updated_at=datetime.fromisoformat(d["updated_at"]),
            version=d["version"],
        )


@dataclass
class MemoryContext:
    """Combined context payload handed to the LLM at prompt-build time."""

    working: list[Turn]
    long_term: list[Fact]

    def format_long_term(self) -> str:
        """Flat, token-efficient profile string injected into the system prompt."""
        if not self.long_term:
            return ""
        parts: list[str] = []
        for fact in self.long_term:
            label = fact.category.capitalize()
            parts.append(f"{label}: {fact.value}")
        return "[User Profile — from memory]\n" + " | ".join(parts)
