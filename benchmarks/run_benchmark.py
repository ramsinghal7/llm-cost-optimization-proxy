"""
Ablation benchmark: sends the same set of test queries through the proxy
with different feature combinations (cache/compression/routing on/off)
and reports token/cost/latency differences.

Usage:
    python benchmarks/run_benchmark.py

Requires the proxy server running locally: uvicorn app.main:app --reload
"""
import requests
import time
import json
import itertools

BASE_URL = "http://localhost:8000"

TEST_QUERIES = [
    "What is the capital of France?",
    "Could you please kindly just tell me what the capital of France is?",
    "What is the capital of France?",  # deliberate near-duplicate for cache test
    "Can you explain step by step how gradient descent works in training neural networks and why the learning rate matters so much for convergence?",
    "What's 15% of 200?",
    "I was wondering if you could possibly explain, in a fairly detailed and thorough way, the difference between supervised and unsupervised machine learning approaches",
]

CONFIGS = {
    "baseline_no_optimization": {"use_cache": False, "use_compression": False, "use_routing": False},
    "cache_only": {"use_cache": True, "use_compression": False, "use_routing": False},
    "compression_only": {"use_cache": False, "use_compression": True, "use_routing": False},
    "routing_only": {"use_cache": False, "use_compression": False, "use_routing": True},
    "all_optimizations": {"use_cache": True, "use_compression": True, "use_routing": True},
}


def run_config(name: str, flags: dict):
    # Reset the server's cache before this config so results aren't
    # contaminated by entries stored during a previous config's run.
    try:
        requests.post(f"{BASE_URL}/reset_cache", timeout=10)
    except requests.exceptions.RequestException:
        print("  WARNING: could not reset cache — restart the server manually between runs")

    results = []
    for query in TEST_QUERIES:
        payload = {"query": query, **flags}
        start = time.time()
        resp = requests.post(f"{BASE_URL}/chat", json=payload, timeout=60)
        elapsed = (time.time() - start) * 1000
        data = resp.json()
        data["_measured_latency_ms"] = elapsed
        results.append(data)
    return {
        "config": name,
        "flags": flags,
        "results": results,
        "total_cost": sum(r.get("estimated_cost", 0) for r in results),
        "total_sent_tokens": sum(r.get("sent_tokens", 0) for r in results),
        "total_tokens_saved": sum(r.get("tokens_saved", 0) for r in results),
        "cache_hits": sum(1 for r in results if r.get("cache_hit")),
        "avg_latency_ms": sum(r.get("_measured_latency_ms", 0) for r in results) / len(results),
    }


def main():
    all_results = []
    for name, flags in CONFIGS.items():
        print(f"Running config: {name}...")
        result = run_config(name, flags)
        all_results.append(result)
        print(f"  cost=${result['total_cost']:.6f}  tokens_saved={result['total_tokens_saved']}  "
              f"cache_hits={result['cache_hits']}  avg_latency={result['avg_latency_ms']:.1f}ms")

    with open("benchmarks/results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved full results to benchmarks/results.json")


if __name__ == "__main__":
    main()