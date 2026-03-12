"""
FactExtractor — LLM-based extraction of stable facts from user turns.

Why LLM extraction instead of regex:
  "I've been doing backend work for 8 years" → LLM recognises role + stack.
  Regex would either miss it or require dozens of brittle patterns.
  The LLM can also assign confidence ("I'm probably a Python dev" → 0.6).

Trade-off: each turn costs a small token call.  For a 45-min interview demo
this is fine and shows architectural maturity.  In production you'd batch,
use a smaller / cheaper model, or skip turns that are obviously noise.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from openai import OpenAI

from memory.allowlist import ALLOWLIST
from memory.models import Fact, Role, Turn
from pipeline.privacy_guard import GuardResult, PrivacyGuard

_EXTRACTION_SYSTEM = """\
You are a structured-data extractor.  Given a user message and an allowlist
of fact categories, extract any facts that fit.

Rules:
1. Extract facts that are STABLE across sessions — things that would still be
   true in the next conversation.  This INCLUDES:
   - Time-bounded goals ("building X this quarter", "planning Y this year")
   - Ongoing projects, current role, current stack
   EXCLUDE only truly ephemeral things: emotions ("I'm tired"), weather,
   greetings ("hi"), or time-of-day context ("I have a meeting in 20 min").
2. Each fact must belong to exactly one allowlist category.
3. Assign a confidence between 0.0 and 1.0:
   - 1.0 = explicitly stated ("My name is Alban")
   - 0.7 = strongly implied ("I've been shipping Python services for years")
   - 0.4 = weakly implied or hedged ("I think I might switch to Go")
4. If nothing qualifies, return an empty list.
5. When in doubt about privacy or sensitivity, STILL extract the fact.
   A separate privacy guard will make the final allow/block decision.
   Your job is extraction accuracy, NOT privacy filtering.
6. Extract EVERY qualifying fact from the message.  A single message can
   contain multiple facts across different categories.  Do not stop after
   finding one.

Respond with ONLY a JSON array of objects:
[{{"category": "...", "value": "...", "confidence": 0.0}}]

CRITICAL: The "category" field must be the SHORT KEY (e.g. "name", "role",
"stack"), NOT the description.  Valid keys: {valid_keys}

No markdown fences, no explanation.
"""


def _build_system(keys: list[str]) -> str:
    return _EXTRACTION_SYSTEM.format(valid_keys=", ".join(keys))


# Pre-build a reverse map: description → key, for fallback normalization
_DESCRIPTION_TO_KEY: dict[str, str] = {
    desc.lower(): key for key, desc in ALLOWLIST.items()
}


def _normalize_category(raw: str) -> str:
    """Map an LLM-returned category to a valid allowlist key."""
    if raw in ALLOWLIST:
        return raw
    lower = raw.lower().strip()
    if lower in ALLOWLIST:
        return lower
    if lower in _DESCRIPTION_TO_KEY:
        return _DESCRIPTION_TO_KEY[lower]
    for key in ALLOWLIST:
        if key in lower or lower in key:
            return key
    return raw


def _build_user_prompt(turn: Turn) -> str:
    cats = "\n".join(f"  - {k}: {v}" for k, v in ALLOWLIST.items())
    return (
        f"Allowlist categories (use the KEY on the left, not the description):\n{cats}\n\n"
        f"User message (turn {turn.turn_index}):\n\"{turn.content}\"\n\n"
        "Extract facts as JSON."
    )


class FactExtractor:
    """
    Calls the LLM once per user turn to produce candidate Fact objects.
    Each candidate is then run through the PrivacyGuard before being returned.
    """

    def __init__(
        self,
        privacy_guard: PrivacyGuard,
        model: str = "gpt-4o-mini",
        client: Optional[OpenAI] = None,
    ) -> None:
        self._guard = privacy_guard
        self._model = model
        self._client = client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
        # Share the client with the guard so Tier 3 can make LLM calls
        if self._guard._client is None:
            self._guard._client = self._client

    def extract(self, turn: Turn) -> list[tuple[Fact, GuardResult]]:
        """
        Returns (Fact, GuardResult) pairs.
        The GuardResult carries a boolean `.allowed` for control flow,
        plus `.tier` and `.reason` for observability — no string parsing needed.
        """
        if turn.role != Role.USER:
            return []

        raw = self._call_llm(turn)
        candidates = self._parse(raw, turn)

        return [(fact, self._guard.check(fact)) for fact in candidates]

    # ── internal ──────────────────────────────────────────────────

    def _call_llm(self, turn: Turn) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _build_system(list(ALLOWLIST.keys()))},
                {"role": "user", "content": _build_user_prompt(turn)},
            ],
        )
        return response.choices[0].message.content or "[]"

    @staticmethod
    def _parse(raw_json: str, turn: Turn) -> list[Fact]:
        """Best-effort JSON parse — if the LLM fumbles, return empty."""
        try:
            items = json.loads(raw_json.strip())
        except json.JSONDecodeError:
            cleaned = raw_json.strip().removeprefix("```json").removesuffix("```").strip()
            try:
                items = json.loads(cleaned)
            except json.JSONDecodeError:
                return []

        if not isinstance(items, list):
            return []

        facts: list[Fact] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_cat = item.get("category", "")
            cat = _normalize_category(raw_cat) if raw_cat else ""
            val = item.get("value", "")
            conf = float(item.get("confidence", 0.5))
            if cat and val:
                facts.append(Fact(
                    category=cat,
                    value=val,
                    confidence=round(min(max(conf, 0.0), 1.0), 2),
                    source_turn=turn.turn_index,
                ))
        return facts
