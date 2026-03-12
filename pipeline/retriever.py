"""
Retriever — decides *when* and *what* long-term facts to inject into the prompt.

Three retrieval triggers:

  1. Session start    — always inject the full user profile.
  2. Explicit ref     — user says "like before", "as I mentioned", etc.
  3. Category overlap — current turn topic overlaps a stored category.

What we do NOT do:
  - Inject long-term memory on every mid-session turn.  Working memory
    already covers recent context; re-injecting wastes tokens.
  - Return everything unconditionally.  Filter to what's relevant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from memory.allowlist import ALLOWLIST
from memory.long_term_memory import LongTermMemory
from memory.models import Fact, Role, Turn


class RetrievalTrigger(str, Enum):
    SESSION_START = "session_start"
    EXPLICIT_REF = "explicit_ref"
    CATEGORY_MATCH = "category_match"
    NONE = "none"


@dataclass
class RetrievalResult:
    trigger: RetrievalTrigger
    facts: list[Fact] = field(default_factory=list)
    matched_categories: list[str] = field(default_factory=list)


_EXPLICIT_REF_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\blike (I said|before|earlier|last time)\b", re.I),
    re.compile(r"\bas (I mentioned|we discussed|I told you)\b", re.I),
    re.compile(r"\bremember (when|that|what)\b", re.I),
    re.compile(r"\byou (already )?know\b", re.I),
    re.compile(r"\bpreviously\b", re.I),
]

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "name":        ["name", "call me", "i'm", "i am"],
    "role":        ["job", "role", "position", "work as", "engineer", "developer", "architect"],
    "preferences": ["prefer", "like it when", "style", "tone", "format", "concise", "verbose"],
    "constraints": ["never", "don't", "avoid", "always", "must"],
    "goals":       ["goal", "objective", "working on", "building", "planning"],
    "stack":       ["python", "javascript", "typescript", "react", "fastapi", "django",
                    "rust", "go", "java", "node", "framework", "library", "tool"],
}


class Retriever:
    def __init__(self, ltm: LongTermMemory) -> None:
        self._ltm = ltm

    def on_session_start(self) -> RetrievalResult:
        """Trigger 1 — full profile injection at the start of every session."""
        facts = self._ltm.retrieve()
        return RetrievalResult(
            trigger=RetrievalTrigger.SESSION_START,
            facts=facts,
        )

    def on_turn(self, turn: Turn) -> RetrievalResult:
        """Triggers 2 + 3 — returns which trigger fired and what was retrieved."""
        if turn.role != Role.USER:
            return RetrievalResult(trigger=RetrievalTrigger.NONE)

        for pat in _EXPLICIT_REF_PATTERNS:
            if pat.search(turn.content):
                facts = self._ltm.retrieve()
                return RetrievalResult(
                    trigger=RetrievalTrigger.EXPLICIT_REF,
                    facts=facts,
                )

        matched = self._match_categories(turn.content)
        if matched:
            facts = self._ltm.retrieve(categories=matched)
            return RetrievalResult(
                trigger=RetrievalTrigger.CATEGORY_MATCH,
                facts=facts,
                matched_categories=matched,
            )

        return RetrievalResult(trigger=RetrievalTrigger.NONE)

    @staticmethod
    def _match_categories(text: str) -> list[str]:
        text_lower = text.lower()
        hits: list[str] = []
        for category, keywords in _CATEGORY_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                hits.append(category)
        return hits
