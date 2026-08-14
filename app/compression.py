"""
Prompt compression: two tiers.

1. Rule-based (free, instant): strips filler phrases, redundant politeness,
   collapses whitespace. Always applied.
2. LLM-based (costs a small-model call): only triggered when the prompt is
   long enough that compression is likely to net-save tokens
   (see COMPLEXITY_WORD_THRESHOLD). This avoids the chicken-and-egg trap of
   spending tokens to compress short prompts where there's nothing to save.
"""
import re
from app.config import COMPLEXITY_WORD_THRESHOLD

FILLER_PATTERNS = [
    r"\bcould you (please )?\b",
    r"\bcan you (please )?\b",
    r"\bwould you (please )?\b",
    r"\bi was wondering if\b",
    r"\bi would like to\b",
    r"\bi want to\b",
    r"\bkindly\b",
    r"\bplease\b",
    r"\bjust\b",
    r"\bactually\b",
    r"\bbasically\b",
    r"\bin order to\b",
    r"\bi think\b",
    r"\bsort of\b",
    r"\bkind of\b",
]


def rule_based_compress(text: str) -> str:
    result = text
    for pattern in FILLER_PATTERNS:
        result = re.sub(pattern, "", result, flags=re.IGNORECASE)
    result = re.sub(r"\s+", " ", result).strip()
    # Capitalize first letter after stripping leading filler
    if result:
        result = result[0].upper() + result[1:]
    return result


def should_llm_compress(text: str) -> bool:
    return len(text.split()) > COMPLEXITY_WORD_THRESHOLD


def build_compression_prompt(text: str) -> str:
    return (
        "Rewrite the following text to use as few tokens as possible while "
        "preserving its full meaning and intent. Do not answer it, just "
        "compress it. Return ONLY the compressed text, nothing else.\n\n"
        f"Text: {text}"
    )
