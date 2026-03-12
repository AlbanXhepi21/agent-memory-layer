"""
Allowlist — the explicit policy contract for long-term memory.

Only facts whose category appears in ALLOWLIST may be persisted.
The descriptions guide the LLM extractor on *what qualifies* for each slot.
"""

ALLOWLIST: dict[str, str] = {
    "name": "The user's name or how they prefer to be addressed",
    "role": "Their job title, position, or professional context",
    "preferences": "How they want responses: tone, format, language, length",
    "constraints": "Hard limits they've stated: never do X, always do Y",
    "goals": "Ongoing objectives that span multiple sessions",
    "stack": "Technologies, tools, languages, or frameworks they work with",
}

# -------------------------------------------------------------------
# Categories that are NEVER stored, even if the LLM tries to extract them.
# These exist as an explicit deny-list for the privacy guard.
# -------------------------------------------------------------------
BLOCKED_CATEGORIES: set[str] = {
    "health",
    "finance",
    "location",           # below city-level
    "third_party_pii",    # personal info about people other than the user
    "authentication",     # passwords, tokens, keys
}

# -------------------------------------------------------------------
# Why certain plausible facts are excluded:
#
# - Emotional state ("I'm excited / frustrated")
#     Transient, not stable — belongs in working memory at best.
#
# - Opinions about others ("my manager is bad at X")
#     Privacy risk, not actionable for the assistant.
#
# - Time-sensitive context ("I'm on deadline today")
#     Stale within hours — working memory only.
#
# - Third-party names in sensitive contexts
#     Even if seemingly harmless, storing "my colleague X has problem Y"
#     leaks someone else's information without consent.
# -------------------------------------------------------------------
