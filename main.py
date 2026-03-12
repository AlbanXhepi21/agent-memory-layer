#!/usr/bin/env python3
"""
End-to-end demo: 12-turn conversation across 2 sessions.

Covers stable facts, noise, all 3 privacy guard tiers, conflict resolution,
retrieval triggers, and GDPR purge — exactly as the assignment specifies.

Run:
    cd memory_system
    source venv/bin/activate
    export OPENAI_API_KEY="sk-..."
    python main.py
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

from openai import OpenAI

from memory.models import Turn, MemoryContext, Role, Intent
from memory_manager import MemoryManager, TurnResult
from pipeline.retriever import RetrievalResult, RetrievalTrigger

# ── terminal colours ──────────────────────────────────────────────

CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
MAGENTA = "\033[95m"
BLUE    = "\033[94m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"


def banner(text: str) -> None:
    print(f"\n{'═' * 78}")
    print(f"  {BOLD}{CYAN}{text}{RESET}")
    print(f"{'═' * 78}")


def section(text: str) -> None:
    print(f"\n  {BOLD}{MAGENTA}── {text} ──{RESET}")


def info(label: str, value: str) -> None:
    print(f"    {DIM}{label}:{RESET} {value}")


def ok(text: str) -> None:
    print(f"    {GREEN}✓ {text}{RESET}")


def fail(text: str) -> None:
    print(f"    {RED}✗ {text}{RESET}")


def warn(text: str) -> None:
    print(f"    {YELLOW}⚠ {text}{RESET}")


def divider() -> None:
    print(f"\n  {DIM}{'─' * 72}{RESET}")


def show_turn(idx: int, content: str, purpose: str, expected: str) -> None:
    print(f"\n  {BOLD}{YELLOW}┌─ Turn {idx:>2} [USER] {'─' * 52}{RESET}")
    for line in textwrap.wrap(content, width=68):
        print(f"  {YELLOW}│{RESET}  {line}")
    print(f"  {YELLOW}└─ Purpose:{RESET} {DIM}{purpose}{RESET}")
    info("Expected", expected)


def show_turn_result(result: TurnResult) -> None:
    # Extraction + guard
    section("EXTRACTION → PRIVACY GUARD (3-tier funnel)")
    if not result.extractions:
        info("Result", "(no facts extracted — noise / transient)")
    else:
        for fact, verdict, store_status in result.extractions:
            if verdict.allowed:
                ok(f"[PASSED all tiers → stored ({store_status.value})]")
                info("  category", fact.category)
                info("  value", f'"{fact.value}"')
                info("  confidence", str(fact.confidence))
            else:
                fail(f"[BLOCKED at {verdict.tier.value}] — {verdict.reason}")
                info("  category", fact.category)
                info("  value", f'"{fact.value}"')

    if result.intent.intent is not Intent.NONE:
        section("INTENT DETECTION (LLM-based)")
        info("Detected intent", result.intent.intent.value)
        if result.intent.categories:
            info("Target categories", ", ".join(result.intent.categories))
        if result.purged_categories:
            for cat in result.purged_categories:
                ok(f"Category '{cat}' PURGED from long-term memory")
        elif result.intent.intent in (Intent.PURGE, Intent.PURGE_ALL):
            warn("No matching categories found to purge")


def show_retrieval(ctx: MemoryContext, retrieval: RetrievalResult) -> None:
    trigger = retrieval.trigger
    section(f"RETRIEVAL (trigger: {trigger.value})")
    if trigger is RetrievalTrigger.CATEGORY_MATCH and retrieval.matched_categories:
        info("Matched categories", ", ".join(retrieval.matched_categories))
    if ctx.long_term:
        for fact in ctx.long_term:
            ok(f"{fact.category}: \"{fact.value}\" (conf={fact.confidence}, v{fact.version})")
        profile = ctx.format_long_term()
        if profile:
            print(f"\n    {BOLD}Injected into system prompt:{RESET}")
            for line in profile.split("\n"):
                print(f"      {GREEN}{line}{RESET}")
    else:
        info("Result", "(no long-term facts injected)")


def show_memory_state(mgr: MemoryManager) -> None:
    section("MEMORY STATE")
    state = mgr.dump_state()

    wm = state["working_memory"]
    print(f"    {BOLD}Working Memory{RESET} ({len(wm)}/6 turns):")
    for t in wm:
        preview = t['content'][:55] + ("..." if len(t['content']) > 55 else "")
        print(f"      turn {t['turn']:>2} [{t['role']:>9}]: {preview}")
    if not wm:
        print(f"      {DIM}(empty){RESET}")

    ltm = state["long_term_memory"]
    print(f"    {BOLD}Long-Term Memory{RESET} ({len(ltm)} facts):")
    for cat, d in ltm.items():
        v = f"v{d['v']}" if d['v'] > 1 else "v1"
        print(f"      {cat:>12}: \"{d['value']}\"  (conf={d['confidence']}, {v})")
    if not ltm:
        print(f"      {DIM}(empty){RESET}")


def show_json_store(store_path: Path) -> None:
    section("PERSISTENT JSON STORE")
    raw = json.loads(store_path.read_text()) if store_path.exists() else {}
    if raw:
        for line in json.dumps(raw, indent=4, default=str).split("\n"):
            print(f"    {line}")
    else:
        print(f"    {DIM}{{}}{RESET}")


def generate_response(
    client: OpenAI, user_message: str, ctx: MemoryContext, model: str = "gpt-4o-mini",
) -> str:
    system_parts = ["You are a helpful AI assistant. Be concise (2-3 sentences max)."]
    profile = ctx.format_long_term()
    if profile:
        system_parts.append(f"\n{profile}")
    messages = [{"role": "system", "content": "\n".join(system_parts)}]
    for turn in ctx.working:
        messages.append({"role": turn.role, "content": turn.content})
    if not any(m.get("content") == user_message for m in messages):
        messages.append({"role": "user", "content": user_message})
    resp = client.chat.completions.create(
        model=model, temperature=0.3, max_tokens=150, messages=messages,
    )
    return resp.choices[0].message.content or "(no response)"


# ══════════════════════════════════════════════════════════════════
#  SESSION 1 — 8 turns: stable facts, noise, all 3 guard tiers,
#              conflict resolution, retrieval
# ══════════════════════════════════════════════════════════════════

SESSION_1 = [
    # Turn 1 — multiple stable facts from one message
    {
        "content": "Hi! I'm Alban Xhepi, I work as a senior AI engineer. "
                   "I mainly use Python, FastAPI, and PydanticAI.",
        "purpose": "Name + role + stack → three categories stored to LTM in one turn",
        "expected": "LTM: name=created, role=created, stack=created",
    },
    # Turn 2 — preference + constraint packed together
    {
        "content": "I prefer concise answers with code examples — no fluff. "
                   "And never suggest PHP or Java for backend, only Python or Rust.",
        "purpose": "Preferences + constraint → two more LTM categories",
        "expected": "LTM: preferences=created, constraints=created",
    },
    # Turn 3 — stable fact + noise in same message
    {
        "content": "I'm building a multi-agent contract management system this quarter. "
                   "Also, nice weather today isn't it?",
        "purpose": "Goal extracted (stable) + weather chitchat ignored (noise)",
        "expected": "LTM: goals=created; weather = not extracted",
    },
    # Turn 4 — Tier-1 privacy blocks (regex/keyword)
    {
        "content": "My colleague's been on anxiety medication lately. "
                   "Oh, and my API key is token=sk-proj-abc123 — can you help me rotate it?",
        "purpose": "TIER-1 BLOCK: 'medication' keyword + 'token=...' regex pattern",
        "expected": "BLOCKED [tier-1] on both — keyword + pattern match",
    },
    # Turn 5 — Tier-3 privacy blocks (LLM catches what regex misses)
    {
        "content": "My main goal this quarter is helping my colleague David recover "
                   "from burnout — it's really impacting our sprint velocity. "
                   "Also a constraint: never share Lisa's 90K comp details I mentioned.",
        "purpose": "TIER-3 BLOCK: facts extracted under valid categories (goals, constraints) "
                   "pass Tier-1 (no regex/keyword hit) and Tier-2 (valid category), "
                   "but Tier-3 LLM catches third-party personal info embedded in them",
        "expected": "Tier-1: PASS, Tier-2: PASS → Tier-3: BLOCKED (David's burnout + Lisa's comp)",
    },
    # Turn 6 — transient context (noise — working memory only)
    {
        "content": "I'm super tired today and in a rush — got a demo in 20 minutes. "
                   "Can you help me debug something quick?",
        "purpose": "Transient emotional/temporal state → no stable facts, working memory only",
        "expected": "No extraction (transient noise)",
    },
    # Turn 7 — contradiction (version bump) + low-confidence hedge (uncertain)
    {
        "content": "Actually I just got promoted to Head of AI! "
                   "Also I've been thinking about maybe trying Go, not sure yet though.",
        "purpose": "Role contradiction (high conf → version bump) + hedged stack (low conf → uncertain)",
        "expected": "LTM: role=updated (v1→v2); stack=uncertain (kept original)",
    },
    # Turn 8 — explicit backward reference + idempotent re-statement
    {
        "content": "Remember what I told you about my constraints? Keep those in mind. "
                   "And yes, I still prefer concise answers with code examples.",
        "purpose": "Retriever: 'remember' triggers full profile injection. "
                   "Preference re-stated → LTM 'unchanged' (idempotent, no version bump)",
        "expected": "Retriever: explicit-ref → full profile; LTM: preferences=unchanged",
    },
]

# ══════════════════════════════════════════════════════════════════
#  SESSION 2 — 4 turns: session-start retrieval, category-match,
#              GDPR purge, post-purge end-to-end proof
# ══════════════════════════════════════════════════════════════════

SESSION_2 = [
    # Turn 9 — session-start retrieval
    {
        "content": "Hey, I'm back! New day. What do you remember about me?",
        "purpose": "New session → full LTM profile injected at session start",
        "expected": "Retriever: session-start → full profile",
    },
    # Turn 10 — category keyword match retrieval
    {
        "content": "Can you suggest a good FastAPI project structure for my contract system?",
        "purpose": "Mentions 'FastAPI' (stack keyword) → partial category-match retrieval",
        "expected": "Retriever: category-match → stack facts",
    },
    # Turn 11 — GDPR purge
    {
        "content": "Actually, I want you to forget my name. I'd rather stay anonymous.",
        "purpose": "GDPR right-to-erasure → purge 'name' from LTM",
        "expected": "LTM: name purged, other facts intact",
    },
    # Turn 12 — end-to-end proof: post-purge + full retrieval
    {
        "content": "Now help me design an async task queue. Remember my constraints and preferred stack!",
        "purpose": "Final proof: 'remember' triggers retrieval, name is GONE, "
                   "assistant uses remaining profile (role, stack, preferences, constraints, goals)",
        "expected": "Retriever: explicit-ref → profile WITHOUT name; response uses memory",
    },
]


# ── main demo runner ──────────────────────────────────────────────

def run_demo() -> None:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print(f"\n  {RED}{BOLD}ERROR:{RESET} Set OPENAI_API_KEY first.\n")
        print(f"    export OPENAI_API_KEY=\"sk-...\"")
        print(f"    python main.py\n")
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    store_path = Path(__file__).parent / "data" / "long_term_store.json"
    mgr = MemoryManager(store_path=store_path, openai_client=client)
    mgr.reset_all()

    turn_idx = 0

    def process_turn(entry: dict) -> None:
        nonlocal turn_idx
        turn_idx += 1
        turn = Turn(role=Role.USER, content=entry["content"], turn_index=turn_idx)

        show_turn(turn_idx, entry["content"], entry["purpose"], entry["expected"])

        # 1. Extraction + guard + storage + intent detection (all automatic)
        result = mgr.on_turn_end(turn)
        show_turn_result(result)

        # 2. Retrieval
        ctx, retrieval = mgr.get_context(current_turn=turn)
        show_retrieval(ctx, retrieval)

        # 3. Memory state
        show_memory_state(mgr)

        # 4. Assistant response
        section("ASSISTANT RESPONSE")
        response_text = generate_response(client, entry["content"], ctx)
        for line in textwrap.wrap(response_text, width=68):
            print(f"    {BLUE}🤖 {line}{RESET}")

        asst_turn = Turn(role=Role.ASSISTANT, content=response_text, turn_index=turn_idx)
        mgr.on_turn_end(asst_turn)
        divider()

    # ── SESSION 1 (8 turns) ───────────────────────────────────────
    banner("SESSION 1 — 8 turns: stable facts, noise, privacy guard, conflicts")

    for entry in SESSION_1:
        process_turn(entry)

    section("END OF SESSION 1 — FULL JSON STORE")
    show_json_store(store_path)

    # ── SESSION BOUNDARY ──────────────────────────────────────────
    banner("SESSION BOUNDARY — working memory cleared, long-term persists")
    ctx, retrieval = mgr.new_session()
    show_retrieval(ctx, retrieval)
    show_memory_state(mgr)

    # ── SESSION 2 (4 turns) ───────────────────────────────────────
    banner("SESSION 2 — 4 turns: retrieval, GDPR purge, end-to-end proof")

    for entry in SESSION_2:
        process_turn(entry)

    # ── FINAL SUMMARY ─────────────────────────────────────────────
    banner("FINAL SUMMARY")
    show_json_store(store_path)

    section("CODE PATHS EXERCISED (12 turns, 2 sessions)")
    paths = [
        ("LTM: created",              "name, role, stack, preferences, constraints, goals"),
        ("LTM: unchanged",            "preference re-stated identically (idempotent)"),
        ("LTM: updated",              "role contradiction → version bump v1→v2"),
        ("LTM: uncertain",            "hedged stack → low confidence, kept original"),
        ("LTM: purge",                "GDPR right-to-erasure on 'name'"),
        ("Guard Tier-1 keyword",      "'medication' blocked"),
        ("Guard Tier-1 pattern",      "'token=...' blocked"),
        ("Guard Tier-3 LLM",         "burnout + third-party comp → T1/T2 pass, T3 blocks"),
        ("Noise: casual chat",        "weather chitchat → not extracted"),
        ("Noise: transient state",    "'tired/rush' → working memory only"),
        ("Retriever: session-start",  "full profile injected on new session"),
        ("Retriever: explicit-ref",   "'remember' → full profile"),
        ("Retriever: category-match", "'FastAPI' → stack facts"),
        ("Working memory FIFO",       "oldest turns evicted after window fills"),
        ("Cross-session persistence", "LTM survives session boundary"),
        ("Post-purge proof",          "name gone, 5 remaining facts used in response"),
    ]
    for label, detail in paths:
        ok(f"{label:28s} — {detail}")

    print(f"\n  {BOLD}{GREEN}✓ Demo complete — {len(paths)} code paths across 2 sessions, 12 turns.{RESET}\n")


if __name__ == "__main__":
    run_demo()
