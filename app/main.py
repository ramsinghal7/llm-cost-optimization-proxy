import time
import json
import os
from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq

from app.config import GROQ_API_KEY
from app.cache import SemanticCache
from app.compression import rule_based_compress, should_llm_compress, build_compression_prompt
from app.router import route
from app.config import LARGE_MODEL
from app.metrics import count_tokens, estimate_cost

app = FastAPI(title="LLM Cost-Optimization Proxy")

cache = SemanticCache()
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs.jsonl")


class ChatRequest(BaseModel):
    query: str
    use_cache: bool = True
    use_compression: bool = True
    use_routing: bool = True


class ChatResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    response: str
    model_used: str
    cache_hit: bool
    cache_similarity: float
    original_tokens: int
    sent_tokens: int
    tokens_saved: int
    estimated_cost: float
    latency_ms: float


def call_groq(model: str, prompt: str) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
    )
    return completion.choices[0].message.content


def log_request(record: dict):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.time()
    original_tokens = count_tokens(req.query)

    # 1. Cache lookup
    cache_hit_entry, similarity = (None, 0.0)
    if req.use_cache:
        cache_hit_entry, similarity = cache.lookup(req.query)

    if cache_hit_entry:
        latency_ms = (time.time() - start) * 1000
        record = {
            "query": req.query, "cache_hit": True, "similarity": similarity,
            "model_used": cache_hit_entry["model"], "original_tokens": original_tokens,
            "sent_tokens": 0, "tokens_saved": original_tokens, "estimated_cost": 0.0,
            "latency_ms": latency_ms,
        }
        log_request(record)
        return ChatResponse(
            response=cache_hit_entry["response"], model_used=cache_hit_entry["model"],
            cache_hit=True, cache_similarity=similarity, original_tokens=original_tokens,
            sent_tokens=0, tokens_saved=original_tokens, estimated_cost=0.0,
            latency_ms=latency_ms,
        )

    # 2. Compression
    processed_query = req.query
    if req.use_compression:
        processed_query = rule_based_compress(processed_query)
        if should_llm_compress(processed_query) and client:
            compressed = call_groq(route(processed_query), build_compression_prompt(processed_query))
            if compressed and len(compressed.split()) < len(processed_query.split()):
                processed_query = compressed.strip()

    sent_tokens = count_tokens(processed_query)

    # 3. Routing
    model = route(processed_query) if req.use_routing else LARGE_MODEL

    # 4. Call LLM
    if not client:
        raise RuntimeError("GROQ_API_KEY not set — add it to your .env file")
    response_text = call_groq(model, processed_query)
    output_tokens = count_tokens(response_text)
    cost = estimate_cost(model, sent_tokens, output_tokens)

    # 5. Store in cache
    if req.use_cache:
        cache.insert(req.query, response_text, model)

    latency_ms = (time.time() - start) * 1000
    tokens_saved = max(0, original_tokens - sent_tokens)

    record = {
        "query": req.query, "cache_hit": False, "similarity": similarity,
        "model_used": model, "original_tokens": original_tokens,
        "sent_tokens": sent_tokens, "tokens_saved": tokens_saved,
        "estimated_cost": cost, "latency_ms": latency_ms,
    }
    log_request(record)

    return ChatResponse(
        response=response_text, model_used=model, cache_hit=False,
        cache_similarity=similarity, original_tokens=original_tokens,
        sent_tokens=sent_tokens, tokens_saved=tokens_saved,
        estimated_cost=cost, latency_ms=latency_ms,
    )


@app.get("/stats")
def stats():
    return cache.stats()


@app.post("/reset_cache")
def reset_cache():
    """Clears the in-memory semantic cache. Used between benchmark configs
    so each configuration is tested against a clean cache, not one seeded
    by a previous run."""
    global cache
    cache = SemanticCache()
    return {"status": "cache reset"}


@app.get("/health")
def health():
    return {"status": "ok"}