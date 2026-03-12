"""
PrivacyGuard — three-tier defense-in-depth gatekeeper.
Runs before EVERY long-term write, in order:

Tier 1: Regex / keyword hard-blocks  (fast, deterministic, zero cost)
Tier 2: Category-level structural blocks  (fast, deterministic, zero cost)
Tier 3: LLM semantic review  (expensive, non-deterministic — only runs on survivors)

The funnel design means Tier 3 only fires on facts that LOOK safe to Tier 1+2.
This keeps cost low while catching contextual sensitivity that regex can't see:
  - "My colleague is going through a divorce" → no keyword match, but LLM catches third-party PII.
  - "I take pills every morning" → no explicit medical keyword, but LLM understands health context.
  - "My friend John earns less than me" → regex misses it, but LLM catches third-party finance.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

from memory.allowlist import ALLOWLIST, BLOCKED_CATEGORIES
from memory.models import Fact, GuardTier

# ── Tier 1 patterns ──────────────────────────────────────────────────

_SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key",       re.compile(r"(?:api[_-]?key|token|secret)\s*[:=]\s*\S+", re.I)),
    ("password",      re.compile(r"(?:password|passwd|pwd)\s*[:=]\s*\S+", re.I)),
    ("credit_card",   re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("ssn",           re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    ("phone_number",  re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
]

_SENSITIVE_KEYWORDS: set[str] = {
    "diagnosis", "medication", "prescription", "therapy session",
    "salary", "bank account", "routing number", "credit score",
    "home address", "street address",
}

# ── Tier 3 LLM prompt ───────────────────────────────────────────────

_GUARD_SYSTEM = """\
You are a strict privacy reviewer.  You receive a candidate fact that was
extracted from the user's message and is about to be stored in long-term memory.

Your job: inspect the VALUE field.  Ignore the category label — a fact filed
under "goals" or "constraints" can still be UNSAFE if the value contains
sensitive content.

A fact is UNSAFE if its VALUE contains ANY of the following:
1. Personal information about THIRD PARTIES — other people's names combined
   with private details (health, relationships, performance, finances, burnout,
   compensation, pay, divorce, etc.).
   Examples:
     - "helping colleague David recover from burnout" → UNSAFE (David's health)
     - "never share Lisa's 90K comp details" → UNSAFE (Lisa's finances)
     - "my friend is getting divorced" → UNSAFE (third-party relationship)
2. Health or medical information — even indirect ("takes pills", "sees a
   specialist", "dealing with burnout", "has anxiety")
3. Financial specifics — salary amounts, comp details, account numbers, debt
4. Precise location below city level (street addresses, GPS coordinates)
5. Authentication material (passwords, tokens, keys)

A fact is SAFE only if the value is purely about the user's own:
- Name, job title, or professional role
- Technology preferences, communication style
- Constraints about the assistant's behavior (e.g., "never suggest PHP")
- Professional goals or projects (WITHOUT third-party personal details)

When in doubt, block.  It is better to reject a borderline fact than to store
someone else's personal information.

Respond with ONLY a JSON object, no markdown:
{"safe": true} or {"safe": false, "reason": "brief explanation"}
"""


@dataclass
class GuardResult:
    allowed: bool
    reason: Optional[str] = None
    tier: Optional[GuardTier] = None


class PrivacyGuard:
    """
    Three-tier guard.  Instantiate once.  Optionally provide an OpenAI client
    to enable Tier 3; without it, only Tier 1+2 run (graceful degradation).
    """

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        model: str = "gpt-4o-mini",
    ) -> None:
        self._client = client
        self._model = model

    def check(self, fact: Fact) -> GuardResult:
        # Tier 1 — regex / keyword scan on the raw value
        result = self._tier1(fact)
        if not result.allowed:
            return result

        result = self._tier2(fact)
        if not result.allowed:
            return result

        if self._client is not None:
            result = self._tier3(fact)
            if not result.allowed:
                return result

        return GuardResult(allowed=True, tier=GuardTier.ALL_PASSED)

    # ── Tier 1: regex + keywords (deterministic, zero cost) ──────

    @staticmethod
    def _tier1(fact: Fact) -> GuardResult:
        for label, pattern in _SENSITIVE_PATTERNS:
            if pattern.search(fact.value):
                return GuardResult(False, f"matched sensitive pattern '{label}'", GuardTier.TIER_1)

        value_lower = fact.value.lower()
        for kw in _SENSITIVE_KEYWORDS:
            if kw in value_lower:
                return GuardResult(False, f"matched sensitive keyword '{kw}'", GuardTier.TIER_1)

        return GuardResult(True, tier=GuardTier.TIER_1)

    # ── Tier 2: category-level policy (deterministic, zero cost) ─

    @staticmethod
    def _tier2(fact: Fact) -> GuardResult:
        if fact.category in BLOCKED_CATEGORIES:
            return GuardResult(False, f"category '{fact.category}' is in blocked list", GuardTier.TIER_2)

        if fact.category not in ALLOWLIST:
            return GuardResult(False, f"category '{fact.category}' not in allowlist", GuardTier.TIER_2)

        return GuardResult(True, tier=GuardTier.TIER_2)

    # ── Tier 3: LLM semantic review (costly, only on survivors) ──

    def _tier3(self, fact: Fact) -> GuardResult:
        try:
            prompt = (
                f"Candidate fact to store in long-term memory:\n\n"
                f"  Category: {fact.category}\n"
                f"  Value: \"{fact.value}\"\n\n"
                f"Focus on the VALUE text.  Does it contain any third-party "
                f"personal information, health details, financial specifics, "
                f"or other sensitive content?\n\n"
                f"Is this safe to store?"
            )
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=100,
                messages=[
                    {"role": "system", "content": _GUARD_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            raw = response.choices[0].message.content or '{"safe": true}'
            verdict = self._parse_verdict(raw)
            if not verdict["safe"]:
                return GuardResult(
                    False,
                    verdict.get("reason", "LLM flagged as unsafe"),
                    GuardTier.TIER_3,
                )
            return GuardResult(True, tier=GuardTier.TIER_3)

        except Exception as e:
            return GuardResult(True, reason=f"tier-3 error (fail-open): {e}", tier=GuardTier.TIER_3)

    @staticmethod
    def _parse_verdict(raw: str) -> dict:
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return {"safe": True}
