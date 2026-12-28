"""Lightweight follow-up query rewriter using the existing Gemini LLM service.

Only calls the LLM when conversation history exists AND the user's question
looks like a short or referential follow-up (e.g. 'What about senior citizens?').
Standalone questions pass straight through with zero extra latency or API cost.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from .llm_service import LLMConfig, generate_response

logger = logging.getLogger(__name__)

_FOLLOW_UP_PREFIXES = (
    "what about",
    "how about",
    "and for",
    "and what",
    "and if",
    "what if",
    "also ",
    "what else",
    "is there",
    "are there",
    "does it",
    "can it",
    "do they",
    "what are its",
    "its ",
    "their ",
    "for that",
    "for those",
    "for them",
    "same for",
)

_REFERENTIAL_WORDS = frozenset(
    {"it", "its", "this", "that", "those", "these", "they", "them", "their", "same", "above"}
)

_REWRITE_SYSTEM_INSTRUCTION = (
    "Rewrite the customer's follow-up question into ONE standalone, clear search query "
    "using the recent conversation context. Do not answer the question. Do not invent "
    "facts, numbers, or product names. Return ONLY the rewritten question."
)


def needs_query_rewrite(question: str, history: list[dict[str, str]]) -> bool:
    """Return True only when a follow-up question needs context to stand alone."""
    if not history or not question:
        return False
    cleaned = question.strip().lower()
    words = re.findall(r"[a-z0-9]+", cleaned)
    if not words:
        return False
    if cleaned.startswith(_FOLLOW_UP_PREFIXES):
        return True
    if len(words) <= 6 and any(w in _REFERENTIAL_WORDS for w in words):
        return True
    if len(words) <= 4:
        return True
    return False


def rewrite_follow_up_query(
    question: str,
    history: list[dict[str, str]],
    *,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    llm_config: LLMConfig | None = None,
    max_history_turns: int = 4,
) -> tuple[str, bool]:
    """Rewrite a referential follow-up question into a standalone retrieval query.

    Returns ``(effective_query, was_rewritten)``. Falls back safely to the
    original question on any error so chat availability is never impacted.
    """
    if not needs_query_rewrite(question, history):
        return question.strip(), False

    recent = history[-max_history_turns:]
    transcript = "\n".join(
        f"{'Customer' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content', '')).strip()[:300]}"
        for m in recent
        if m.get("content")
    )
    if not transcript:
        return question.strip(), False

    prompt = (
        f"Recent conversation:\n{transcript}\n\n"
        f"Follow-up question: {question.strip()}\n\n"
        "Standalone question:"
    )

    try:
        active_llm = llm_fn or generate_response
        result = active_llm(
            prompt=prompt,
            system_instruction=_REWRITE_SYSTEM_INSTRUCTION,
            **({"config": llm_config} if llm_fn is None and llm_config else {}),
        )
        if result.get("status") != "success":
            return question.strip(), False
        rewritten = str(result.get("text") or "").strip().strip('"').strip("'")
        if not rewritten or len(rewritten) > 400 or "\n" in rewritten:
            return question.strip(), False
        logger.info("Rewrote follow-up query -> %r", rewritten[:120])
        return rewritten, True
    except Exception as exc:
        logger.warning("Query rewrite skipped due to error: %s", exc)
        return question.strip(), False
