"""
WorkingMemory — session-scoped sliding window of recent turns.

Design choices:
  - Max window: 6 turns (configurable).  Enough for conversational
    coherence without dominating the context window.
  - Eviction: FIFO — oldest turn drops when the window is full.
  - Persistence: none.  If the session dies, working memory is gone.
    That's intentional — it's ephemeral by design.
"""

from __future__ import annotations

from memory.models import Turn


class WorkingMemory:
    def __init__(self, max_turns: int = 6) -> None:
        self._max_turns = max_turns
        self._turns: list[Turn] = []

    # ── public interface ──────────────────────────────────────────

    def add(self, turn: Turn) -> None:
        self._turns.append(turn)
        if len(self._turns) > self._max_turns:
            self._turns.pop(0)

    def get_turns(self) -> list[Turn]:
        return list(self._turns)

    def clear(self) -> None:
        """Called on session end — explicitly destroys all ephemeral context."""
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)

    # ── diagnostics ───────────────────────────────────────────────

    def dump(self) -> list[dict]:
        return [
            {"role": t.role.value, "turn": t.turn_index, "content": t.content[:80]}
            for t in self._turns
        ]
