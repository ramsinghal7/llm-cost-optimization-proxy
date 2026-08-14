from app.config import MODEL_PRICING

# Token counting approximation.
# Tries tiktoken's cl100k_base first (accurate, but requires a one-time
# download from OpenAI's servers). Falls back to a documented heuristic
# (~4 chars/token, which is a standard rule-of-thumb across GPT/Llama-family
# tokenizers) when offline — e.g. in sandboxed/restricted-network environments.
try:
    import tiktoken
    _encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_encoder.encode(text or ""))
except Exception:
    def count_tokens(text: str) -> int:
        text = text or ""
        return max(1, round(len(text) / 4)) if text else 0


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model)
    if not pricing:
        return 0.0
    return (input_tokens / 1_000_000) * pricing["input"] + \
           (output_tokens / 1_000_000) * pricing["output"]
