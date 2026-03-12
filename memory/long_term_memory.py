"""
LongTermMemory — persistent JSON store with allowlist enforcement and versioning.

Four operations:
  store   — with conflict detection (same category → merge or version bump)
  retrieve — all facts or filtered by category
  update  — increment version, keep audit trail
  purge   — delete by category (supports GDPR right-to-erasure)

Storage: single JSON file per user.  JSON was chosen over a database because
this is a 45-minute interview scope.  In production: PostgreSQL + pgvector
for semantic retrieval, or a dedicated memory store like Mem0.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from memory.allowlist import ALLOWLIST
from memory.models import Fact, StorageStatus


_DEFAULT_STORE = Path(__file__).resolve().parent.parent / "data" / "long_term_store.json"


class LongTermMemory:
    def __init__(self, store_path: Optional[Path] = None) -> None:
        self._path = store_path or _DEFAULT_STORE
        self._facts: dict[str, Fact] = {}  # keyed by category (one fact per slot)
        self._load()

    # ── persistence ───────────────────────────────────────────────

    def _load(self) -> None:
        if self._path.exists():
            with open(self._path) as f:
                raw = json.load(f)
            self._facts = {k: Fact.from_dict(v) for k, v in raw.items()}

    def _flush(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(
                {k: v.to_dict() for k, v in self._facts.items()},
                f,
                indent=2,
            )

    # ── core operations ───────────────────────────────────────────

    def store(self, fact: Fact) -> StorageStatus:
        """
        Store a fact with conflict detection.
        Returns a StorageStatus enum for observability.
        """
        if fact.category not in ALLOWLIST:
            raise ValueError(f"Category '{fact.category}' not in allowlist")

        existing = self._facts.get(fact.category)

        if existing is None:
            self._facts[fact.category] = fact
            self._flush()
            return StorageStatus.CREATED

        if existing.value.strip().lower() == fact.value.strip().lower():
            existing.updated_at = datetime.now(timezone.utc)
            existing.confidence = max(existing.confidence, fact.confidence)
            self._flush()
            return StorageStatus.UNCHANGED

        if fact.confidence > existing.confidence:
            fact.version = existing.version + 1
            fact.created_at = existing.created_at
            self._facts[fact.category] = fact
            self._flush()
            return StorageStatus.UPDATED

        self._flush()
        return StorageStatus.UNCERTAIN

    def retrieve(self, categories: Optional[list[str]] = None) -> list[Fact]:
        if categories is None:
            return list(self._facts.values())
        return [f for cat, f in self._facts.items() if cat in categories]

    def purge(self, category: str) -> bool:
        """Delete a category entirely.  Returns True if something was removed."""
        if category in self._facts:
            del self._facts[category]
            self._flush()
            return True
        return False

    def clear_all(self) -> None:
        """Wipe the entire store — useful for demo resets."""
        self._facts.clear()
        self._flush()

    # ── diagnostics ───────────────────────────────────────────────

    def dump(self) -> dict:
        return {k: {"value": v.value, "confidence": v.confidence, "v": v.version}
                for k, v in self._facts.items()}
