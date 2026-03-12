# Two-Layer Memory System

A working memory + long-term memory architecture for LLM-based assistants that extracts, stores, retrieves, and protects user facts across sessions.

## Quick Start

```bash
cd memory_system
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
python main.py
```

The demo runs a 12-turn conversation across 2 sessions, exercising every code path: fact extraction, all three privacy guard tiers, conflict resolution, retrieval triggers, GDPR purge, and cross-session persistence.

## Architecture

The system splits memory into two layers, each solving a different problem:

- **Working Memory** — a sliding window (6 turns) of raw conversation. Session-scoped, ephemeral, no extraction needed. Keeps the LLM coherent within a conversation.
- **Long-Term Memory** — structured facts extracted by the LLM, validated by a three-tier privacy guard, and persisted to a JSON store. Survives across sessions.

A thin `MemoryManager` orchestrator wires five components together without owning any logic itself:

| Component | Role |
|---|---|
| `FactExtractor` | LLM call per user turn → structured facts with confidence scores |
| `PrivacyGuard` | Three-tier gate (regex → category blocks → LLM semantic review) before every write |
| `LongTermMemory` | JSON store with versioning, conflict resolution, and purge support |
| `Retriever` | Three-trigger strategy deciding *when* to inject stored facts into the prompt |
| `IntentDetector` | LLM-based detection of memory-management requests (purge, purge-all) |

## How It Works — Turn Lifecycle

For each user turn, the system runs this pipeline:

1. **Append to working memory** (FIFO, max 6 turns).
2. **LLM extraction** — the extractor sends the message + allowlist categories to the LLM, which returns structured `{category, value, confidence}` objects. A normalizer maps any LLM-returned descriptions back to allowlist keys.
3. **Three-tier privacy guard** — each candidate fact passes through:
   - *Tier 1* — regex/keyword scan (API keys, SSNs, "medication", "salary") — deterministic, zero cost.
   - *Tier 2* — category policy (blocked categories + allowlist enforcement) — deterministic, zero cost.
   - *Tier 3* — LLM semantic review — catches contextual sensitivity that regex misses (e.g., third-party health info embedded in a valid "goals" fact). Only runs on Tier 1+2 survivors.
4. **Store to long-term memory** — with conflict detection:
   - Same value → `unchanged` (idempotent, no version bump).
   - Different value + higher confidence → `updated` (version bump).
   - Different value + lower confidence → `uncertain` (keeps original).
5. **Intent detection** — a separate LLM call checks if the user is requesting a memory operation (e.g., "forget my name" → `purge(name)`).
6. **Retrieval** — decides whether to inject long-term facts into the next prompt, triggered by: session start, explicit backward reference, or category keyword overlap.

## Demo Scenarios (12 turns, 2 sessions)

| Turn | What It Tests |
|---:|---|
| 1 | Multi-fact extraction: name + role + stack stored in one turn |
| 2 | Preferences + constraints stored |
| 3 | Stable goal extracted, weather noise ignored |
| 4 | **Tier-1 block**: `medication` keyword + `token=...` regex pattern |
| 5 | **Tier-3 block**: facts pass Tier 1+2 under valid categories, LLM catches third-party info |
| 6 | Transient state (tired, in a rush) — working memory only, nothing extracted |
| 7 | Role contradiction → version bump; hedged stack → uncertain (kept original) |
| 8 | Explicit backward reference triggers full profile retrieval; idempotent re-statement |
| 9 | New session → session-start retrieval injects full profile |
| 10 | Category keyword match → partial retrieval (stack facts) |
| 11 | GDPR purge → LLM intent detector identifies "forget my name" |
| 12 | Post-purge proof: name gone, remaining profile used in response |

## Key Decisions & Tradeoffs

**LLM-based extraction over regex.** Regex can't parse "I've shipped Python for 8 years" into `role: backend engineer` + `stack: Python`, and it can't assign low confidence to hedged statements. The tradeoff is cost — one LLM call per user turn. Mitigated via batching, cheaper models, and noise short-circuiting.

**Extractor defers privacy to the guard.** The extractor's job is extraction accuracy — it extracts even borderline facts and lets the privacy guard make the block/allow decision. This is defense-in-depth: each component has a single responsibility.

**Confidence scoring + versioning.** Facts aren't binary. "My name is Alban" (1.0) differs from "I might switch to Rust" (0.5). Higher confidence wins on conflicts; lower confidence flags as uncertain. Version tracking keeps an audit trail.

**Three-tier privacy guard.** Tier 1 (regex) is deterministic and catches known patterns. Tier 2 (category) enforces structural policy. Tier 3 (LLM) catches what rules can't — like third-party health info disguised as a goal. The funnel keeps cost low: only Tier 1+2 survivors reach the expensive LLM check.

**LLM-based intent detection.** Purge requests come in many forms ("forget", "delete", "stop remembering", "I don't want you to know"). An LLM handles all phrasings naturally; regex would need dozens of brittle patterns.

**Enum-based control flow.** All status values (`Role`, `StorageStatus`, `GuardTier`, `Intent`, `RetrievalTrigger`) are Python enums, not strings. This prevents silent bugs from typos or string mismatches and makes the codebase grep-friendly.

**Category normalization.** The LLM sometimes returns the allowlist description instead of the key. A normalizer maps descriptions back to keys via a pre-built reverse lookup, with fuzzy fallback.

## What I'd Do with More Time

- **Semantic retrieval with embeddings** — keyword matching is brittle; cosine similarity against fact embeddings would be more robust.
- **TTL + confidence decay** — facts should lose reliability over time and require re-confirmation.
- **Async extraction** — extract facts after the response is sent so the user doesn't pay the latency.

## File Layout

| File | Responsibility |
|---|---|
| `memory/models.py` | Dataclasses (`Turn`, `Fact`, `MemoryContext`) + enums (`Role`, `StorageStatus`, `GuardTier`, `Intent`) |
| `memory/allowlist.py` | Explicit policy — which categories are storable + blocked categories |
| `memory/working_memory.py` | FIFO sliding window, session-scoped |
| `memory/long_term_memory.py` | JSON persistence, conflict resolution, versioning, purge |
| `pipeline/extractor.py` | LLM-based fact extraction with category normalization |
| `pipeline/privacy_guard.py` | Three-tier guard: regex → category → LLM semantic review |
| `pipeline/retriever.py` | Three-trigger retrieval strategy with `RetrievalResult` reporting |
| `pipeline/intent_detector.py` | LLM-based memory-management intent detection (purge, purge-all) |
| `memory_manager.py` | Thin orchestrator wiring all five components |
| `main.py` | 12-turn demo across 2 sessions exercising every code path |
| `docs/reasoning.md` | Extended architectural reasoning and tradeoffs |
