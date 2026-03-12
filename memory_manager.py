"""
MemoryManager — the single public API for the memory system.

This class does NO logic itself.  It only coordinates the five components:
  WorkingMemory, LongTermMemory, FactExtractor, Retriever, IntentDetector.

Why thin?  Because every time an orchestrator accumulates real logic it
becomes impossible to unit-test.  Each component is independently testable;
the manager just wires them together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from memory.long_term_memory import LongTermMemory
from memory.models import Fact, Intent, MemoryContext, Role, StorageStatus, Turn
from memory.working_memory import WorkingMemory
from pipeline.extractor import FactExtractor
from pipeline.intent_detector import IntentDetector, MemoryIntent
from pipeline.privacy_guard import GuardResult, PrivacyGuard
from pipeline.retriever import Retriever, RetrievalResult, RetrievalTrigger


@dataclass
class TurnResult:
    """Everything that happened during a single on_turn_end call."""

    extractions: list[tuple[Fact, GuardResult, StorageStatus | None]] = field(default_factory=list)
    intent: MemoryIntent = field(default_factory=MemoryIntent)
    purged_categories: list[str] = field(default_factory=list)


class MemoryManager:
    def __init__(
        self,
        store_path: Optional[Path] = None,
        working_window: int = 6,
        extractor_model: str = "gpt-4.1-nano",
        openai_client: Optional["OpenAI"] = None,
    ) -> None:
        from openai import OpenAI as _OpenAI
        client = openai_client or _OpenAI()
        self._client = client
        self._model = extractor_model
        self._guard = PrivacyGuard(client=client, model=extractor_model)
        self._working = WorkingMemory(max_turns=working_window)
        self._ltm = LongTermMemory(store_path=store_path)
        self._extractor = FactExtractor(
            privacy_guard=self._guard, model=extractor_model, client=client,
        )
        self._intent = IntentDetector(client=client, model=extractor_model)
        self._retriever = Retriever(self._ltm)

    # ── per-turn hook ─────────────────────────────────────────────

    def on_turn_end(self, turn: Turn) -> TurnResult:
        """
        Called after every conversational turn.

        1. Append to working memory.
        2. Extract candidate facts (LLM call, user turns only).
        3. Privacy guard runs inside the extractor.
        4. Store safe facts in long-term memory.
        5. Detect memory-management intents (purge, etc.).
        6. Execute any detected purge operations.

        Returns a TurnResult with full observability.
        """
        self._working.add(turn)
        result = TurnResult()

        if turn.role != Role.USER:
            return result

        extractions = self._extractor.extract(turn)
        for fact, verdict in extractions:
            if verdict.allowed:
                store_status = self._ltm.store(fact)
                result.extractions.append((fact, verdict, store_status))
            else:
                result.extractions.append((fact, verdict, None))

        intent = self._intent.detect(turn.content)
        result.intent = intent

        if intent.intent is Intent.PURGE:
            for cat in intent.categories:
                if self._ltm.purge(cat):
                    result.purged_categories.append(cat)

        elif intent.intent is Intent.PURGE_ALL:
            all_facts = self._ltm.retrieve()
            for fact in all_facts:
                if self._ltm.purge(fact.category):
                    result.purged_categories.append(fact.category)

        return result

    # ── context retrieval ─────────────────────────────────────────

    def get_context(
        self, current_turn: Optional[Turn] = None,
    ) -> tuple[MemoryContext, RetrievalResult]:
        """
        Returns (MemoryContext, RetrievalResult) so callers know
        exactly which trigger fired and what was injected.
        """
        working_turns = self._working.get_turns()
        if current_turn is not None:
            retrieval = self._retriever.on_turn(current_turn)
        else:
            retrieval = self._retriever.on_session_start()
        ctx = MemoryContext(working=working_turns, long_term=retrieval.facts)
        return ctx, retrieval

    # ── session lifecycle ─────────────────────────────────────────

    def new_session(self) -> tuple[MemoryContext, RetrievalResult]:
        self._working.clear()
        return self.get_context()

    # ── diagnostics ───────────────────────────────────────────────

    def dump_state(self) -> dict:
        return {
            "working_memory": self._working.dump(),
            "long_term_memory": self._ltm.dump(),
        }

    def reset_all(self) -> None:
        self._working.clear()
        self._ltm.clear_all()
