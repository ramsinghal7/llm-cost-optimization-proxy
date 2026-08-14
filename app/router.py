"""
Model routing: decide whether a query needs the large model or can be
handled by the small/cheap model.

Heuristic v1 (fast, free, no extra API call):
- word count above threshold -> complex -> large model
- presence of reasoning/coding/multi-step keywords -> large model
- otherwise -> small model

This is intentionally simple and documented as a heuristic baseline;
the ablation study should compare it against "always large" and
"always small" to show the actual cost/quality tradeoff.
"""
from app.config import SMALL_MODEL, LARGE_MODEL, COMPLEXITY_WORD_THRESHOLD

COMPLEX_KEYWORDS = [
    "explain", "why", "analyze", "compare", "design", "architecture",
    "debug", "optimize", "prove", "derive", "step by step", "reasoning",
    "code", "algorithm", "write a function", "summarize"
]


def route(query: str) -> str:
    word_count = len(query.split())
    lower = query.lower()

    if word_count > COMPLEXITY_WORD_THRESHOLD:
        return LARGE_MODEL

    if any(keyword in lower for keyword in COMPLEX_KEYWORDS):
        return LARGE_MODEL

    return SMALL_MODEL
