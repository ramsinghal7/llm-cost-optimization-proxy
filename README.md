# LLM Cost-Optimization Proxy

A lightweight FastAPI middleware that sits **between your application and an
LLM API**, cutting the cost per query using three independent, toggleable
strategies — semantic caching, prompt compression, and model routing — with
built-in metrics so every request reports exactly how many tokens and how
much cost it saved.

Built as a learned, from-scratch reimplementation of ideas found in
production tools like **LiteLLM**, **GPTCache**, and **Portkey** — this is
not a claim of novelty. The contribution is (a) a clean, minimal
implementation of each technique in isolation, and (b) an **ablation study**
measuring which component actually saves the most, and under what
conditions — see [Benchmarking](#benchmarking--ablation-study).

## Why this exists

Every LLM API call is billed by token. Most applications waste money in the
same three ways:

| Problem | This proxy's fix |
|---|---|
| Same/similar questions asked repeatedly | **Semantic cache** — skip the LLM call entirely on a near-duplicate |
| Prompts padded with filler ("could you please kindly...") | **Compression** — strip filler for free; LLM-rewrite only when it's actually worth the extra call |
| Every query sent to the most expensive model | **Routing** — send simple queries to a small/cheap model, complex ones to a large model |

## How it works

```
 incoming query
       │
       ▼
 ┌─────────────┐   hit    ┌────────────────────┐
 │ 1. Semantic │─────────▶│ return cached answer│  (0 tokens, $0, ~instant)
 │    Cache    │          └────────────────────┘
 └─────────────┘
       │ miss
       ▼
 ┌─────────────┐
 │ 2. Compress │  rule-based filler strip (free, always)
 │    Prompt   │  + LLM rewrite (only if still >40 words)
 └─────────────┘
       │
       ▼
 ┌─────────────┐
 │ 3. Route to │  small model  (simple/short query)
 │    a Model  │  large model  (complex/long query)
 └─────────────┘
       │
       ▼
   call the real LLM API (Groq)
       │
       ▼
  save query+answer to cache, log metrics, return response
```

### 1. Semantic caching (`app/cache.py`)

A plain dictionary cache only catches *exact* repeats. This one catches
*meaning* repeats — "capital of France?" and "what's the capital of
France?" should both hit the same cache entry.

- `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally, free) turns each
  query into a 384-dimensional vector — an **embedding** — where similar
  meaning ⇒ similar vector.
- `FAISS` (`IndexFlatIP`) stores these vectors and does fast nearest-neighbor
  search: given a new query's vector, find the closest one seen before.
- If the cosine similarity to the closest match is ≥ `CACHE_SIMILARITY_THRESHOLD`
  (default `0.92`), it's treated as a duplicate — return the saved answer,
  **skip the LLM call entirely** (0 tokens, $0, millisecond latency).
- Otherwise, call the LLM as normal, then store the new query+answer pair for
  next time.

### 2. Prompt compression (`app/compression.py`)

Two tiers, to avoid a "spending tokens to save tokens" trap:

- **Rule-based (always applied, free):** regex strips filler phrases —
  "could you please", "kindly", "just", "I was wondering if", etc. — pure
  text cleanup, no API call, instant.
- **LLM-based (conditional):** only triggered if the prompt is *still* longer
  than `COMPLEXITY_WORD_THRESHOLD` (default 40 words) after rule-based
  cleanup. Below that, an LLM rewrite would cost more tokens than it saves,
  so it's skipped. Above it, a small model rewrites the prompt more
  concisely before it's sent onward.

### 3. Model routing (`app/router.py`)

A heuristic — word count *and* keyword matching (e.g. "explain", "debug",
"analyze", "code") — decides whether a query needs the large model or can be
handled by a cheap small model. Word count alone is a weak signal ("explain
quantum entanglement" is short but hard), so keywords catch that case.
Intentionally simple for v1; a trained classifier is a natural extension
(see [Future Work](#future-work)).

## Stack

- FastAPI (proxy server)
- Groq API (free-tier LLM inference, OpenAI-compatible)
- sentence-transformers + FAISS (local semantic cache, no external API cost)
- tiktoken (token counting, with an offline heuristic fallback)

## Setup

```bash
git clone <your-repo-url>
cd llm-cost-proxy
pip install -r requirements.txt
cp .env.example .env
# add your free Groq API key to .env → https://console.groq.com
uvicorn app.main:app --reload
```

Server runs at `http://localhost:8000`. Interactive test UI (recommended for
first run) is at **`http://localhost:8000/docs`**.

> Note: `/chat` only accepts `POST` — opening it directly in a browser (a
> `GET` request) will show `405 Method Not Allowed`. That's expected; use
> `/docs`, or the examples below.

## Usage

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain how transformers work", "use_cache": true, "use_compression": true, "use_routing": true}'
```

PowerShell:
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/chat" -Method Post -ContentType "application/json" -Body '{"query": "Explain how transformers work"}'
```

Example response:
```json
{
  "response": "Transformers process input using self-attention...",
  "model_used": "llama-3.3-70b-versatile",
  "cache_hit": false,
  "cache_similarity": 0.0,
  "original_tokens": 11,
  "sent_tokens": 6,
  "tokens_saved": 5,
  "estimated_cost": 0.0000041,
  "latency_ms": 620.4
}
```

Ask the exact same (or a near-duplicate) question again and you'll get
`"cache_hit": true`, `"estimated_cost": 0.0`, and latency in the
single-digit milliseconds — the semantic cache short-circuited the LLM call
entirely.

## Benchmarking / ablation study

```bash
python benchmarks/run_benchmark.py
```

Runs the same set of test queries — including a deliberate near-duplicate
pair, short factual queries, and long explanatory queries — through five
configurations, resetting the semantic cache between each so results are
comparable and not contaminated by an earlier config's cache entries.

| Config | Cache | Compression | Routing |
|---|:-:|:-:|:-:|
| `baseline_no_optimization` | ✗ | ✗ | ✗ |
| `cache_only` | ✓ | ✗ | ✗ |
| `compression_only` | ✗ | ✓ | ✗ |
| `routing_only` | ✗ | ✗ | ✓ |
| `all_optimizations` | ✓ | ✓ | ✓ |

Results are saved to `benchmarks/results.json`.

### Results (6-query test set, Groq `llama-3.1-8b-instant` / `llama-3.3-70b-versatile`)

| Config | Total Cost | Tokens Sent | Tokens Saved | Cache Hits | Avg Latency |
|---|---|---|---|---|---|
| Baseline (nothing on) | $0.000912 | 90 | 0 | 0 | 2867 ms |
| Cache only | $0.000888 | 69 | 21 | 2 | 3291 ms |
| Compression only | $0.000905 | 80 | 10 | 0 | 2714 ms |
| Routing only | $0.000847 | 90 | 0 | 0 | 2701 ms |
| **All combined** | **$0.000843** | **64** | **26** | **2** | 2786 ms |

**Takeaways:**

- **Combining all three optimizations reduced total cost by ~7.6% and total
  tokens sent by ~29%** versus no optimization at all, on this test set.
- **Model routing had the single biggest individual cost impact** (~7.1%
  reduction alone) — several test queries were simple enough for the cheap
  small model, and routing catches that automatically.
- **Semantic caching saved the most tokens** (21–26 out of 90), but its cost
  impact compounds further when paired with routing: cached answers are
  then generated cheaply in the first place, rather than being expensive
  70B-model responses saved for reuse.
- **Compression's impact was modest here** (10/90 tokens) because the test
  queries weren't heavily padded with filler to begin with — a limitation
  of a small, hand-picked benchmark. On real user input (which tends to be
  far wordier), compression would be expected to save more. A natural next
  step is re-running this against a larger, more realistic query log.
- This test set had only one genuine repeated question (asked 3 different
  ways), so the cache's real advantage — which compounds with query volume
  and repetition rate — is understated here relative to a production
  workload like a support bot.

## Project structure

```
llm-cost-proxy/
├── app/
│   ├── main.py         # FastAPI app — /chat endpoint, ties everything together
│   ├── cache.py         # Semantic cache (sentence-transformers + FAISS)
│   ├── compression.py   # Rule-based + conditional LLM-based prompt compression
│   ├── router.py         # Small-model vs large-model routing heuristic
│   ├── metrics.py        # Token counting + cost estimation
│   └── config.py          # Thresholds, model names, pricing table (.env-driven)
├── benchmarks/
│   └── run_benchmark.py    # Ablation study across all on/off feature combinations
├── requirements.txt
├── .env.example
└── README.md
```

## Design notes

- **Why local embeddings for caching, not an API call?** Keeps caching
  itself free and fast — no point spending tokens to decide whether to
  spend tokens.
- **Why threshold-gate LLM compression?** Compressing a 10-word prompt
  with another LLM call costs more than it saves. Only prompts above
  `COMPLEXITY_WORD_THRESHOLD` (default 40 words) get the LLM compression
  pass; everything else gets free rule-based cleanup only. This is a
  deliberate fix for the "spending tokens to save tokens" tradeoff.
- **Routing heuristic is intentionally simple** (word count + keyword
  match) for v1, to keep the ablation baseline interpretable. A trained
  classifier is a natural next step (see below).
- **Cache stores the original query, not the compressed one** — so a
  future near-duplicate of the *original* phrasing still matches correctly.
- **A `/reset_cache` endpoint exists specifically for fair benchmarking** —
  without it, later configs in the ablation study would benefit from cache
  entries seeded by earlier configs, inflating their apparent savings. This
  was an actual bug caught during benchmarking (see commit history) — an
  early results run showed a suspicious 100% cache hit rate on the
  `all_optimizations` config, traced back to cache contamination from the
  `cache_only` run before it.

## Future work

- Replace the routing heuristic with a small trained classifier
  (e.g. logistic regression on embedding features)
- Persistent vector store (e.g. `faiss` on disk, or Redis) instead of
  in-memory cache, for use across server restarts
- Support additional LLM providers behind the same interface (OpenAI,
  Anthropic, Gemini)
- Streamlit/React dashboard for live cache-hit-rate and cost-saved metrics

## Known limitations

- Token counts use `cl100k_base` (OpenAI's tokenizer) as an approximation
  since Groq/Llama models don't expose a public tokenizer via `tiktoken`;
  documented as an approximation, not exact.
- Cache is in-memory (FAISS `IndexFlatIP`) — fine for a demo/benchmark,
  would move to a persistent vector store for production use.
- Pricing figures in `config.py` are illustrative (based on typical Groq
  list pricing) since the free tier itself is $0 — used only to produce
  a comparable "cost saved" estimate for the writeup.
