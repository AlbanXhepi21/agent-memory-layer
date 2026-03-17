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

from dataclasses import dataclass, field

from openai import OpenAI
from pydantic import BaseModel

from memory.allowlist import ALLOWLIST
from memory.models import Intent


class _IntentResponse(BaseModel):
    intent: str
    categories: list[str]

_INTENT_SYSTEM = """\
You analyse user messages for memory-management requests.
The user may ask the assistant to forget, delete, or stop remembering
certain information.

Known memory categories: {categories}

Classify the user's intent:
- "purge" with specific categories if the user wants to DELETE specific info
- "purge_all" with empty categories if the user wants to DELETE ALL stored info
- "none" with empty categories if there is NO memory-management request

Rules:
- "forget my name" → purge ["name"]
- "delete everything you know" → purge_all
- "stop remembering my preferences" → purge ["preferences"]
- "I don't want you to know my role" → purge ["role"]
- Normal conversation (even mentioning memory) → none
- "what do you remember?" is NOT a deletion request → none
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
            response = self._client.responses.parse(
                model=self._model,
                temperature=0.0,
                input=[
                    {"role": "system", "content": self._system},
                    {"role": "user", "content": message},
                ],
                text_format=_IntentResponse,
            )
            parsed = response.output_parsed
            if parsed is None:
                return MemoryIntent()

            try:
                intent = Intent(parsed.intent)
            except ValueError:
                return MemoryIntent()

            valid_cats = [c for c in parsed.categories if c in ALLOWLIST]
            return MemoryIntent(intent=intent, categories=valid_cats)
        except Exception:
            return MemoryIntent()
