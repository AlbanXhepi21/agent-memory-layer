"""
IntentDetector — LLM-based detection of memory-management intents.

Runs on every user turn (alongside extraction) to detect requests like:
  - "forget my name"         → purge(name)
  - "delete everything"      → purge_all
  - "what do you know?"      → inspect (not acted on here, just flagged)

Why LLM-based:
  Regex would need patterns for every phrasing of "forget", "delete",
  "remove", "erase", "stop remembering", "I don't want you to know"...
  The LLM handles all of these naturally.

Cost: one small LLM call per user turn (~50 tokens).  In practice this
could be batched with extraction into a single call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from memory.allowlist import ALLOWLIST
from memory.models import Intent

_INTENT_SYSTEM = """\
You analyse user messages for memory-management requests.
The user may ask the assistant to forget, delete, or stop remembering
certain information.

Known memory categories: {categories}

If the user wants to DELETE specific information, respond:
{{"intent": "purge", "categories": ["category1", "category2"]}}

If the user wants to DELETE ALL stored information, respond:
{{"intent": "purge_all", "categories": []}}

If there is NO memory-management request, respond:
{{"intent": "none", "categories": []}}

Rules:
- "forget my name" → purge ["name"]
- "delete everything you know" → purge_all
- "stop remembering my preferences" → purge ["preferences"]
- "I don't want you to know my role" → purge ["role"]
- Normal conversation (even mentioning memory) → none
- "what do you remember?" is NOT a deletion request → none

Respond with ONLY the JSON object, no markdown.
"""


@dataclass
class MemoryIntent:
    intent: Intent = Intent.NONE
    categories: list[str] = field(default_factory=list)


class IntentDetector:
    def __init__(self, client: OpenAI, model: str = "gpt-4o-mini") -> None:
        self._client = client
        self._model = model
        self._system = _INTENT_SYSTEM.format(
            categories=", ".join(ALLOWLIST.keys())
        )

    def detect(self, message: str) -> MemoryIntent:
        """Detect memory-management intent from a user message."""
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=80,
                messages=[
                    {"role": "system", "content": self._system},
                    {"role": "user", "content": message},
                ],
            )
            raw = response.choices[0].message.content or '{"intent": "none"}'
            return self._parse(raw)
        except Exception:
            return MemoryIntent()

    @staticmethod
    def _parse(raw: str) -> MemoryIntent:
        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                return MemoryIntent()

        raw_intent = data.get("intent", "none")
        categories = data.get("categories", [])

        try:
            intent = Intent(raw_intent)
        except ValueError:
            return MemoryIntent()

        valid_cats = [c for c in categories if c in ALLOWLIST]
        return MemoryIntent(intent=intent, categories=valid_cats)
