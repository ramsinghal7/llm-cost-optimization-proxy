import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.92"))
SMALL_MODEL = os.getenv("SMALL_MODEL", "llama-3.1-8b-instant")
LARGE_MODEL = os.getenv("LARGE_MODEL", "llama-3.3-70b-versatile")
COMPLEXITY_WORD_THRESHOLD = int(os.getenv("COMPLEXITY_WORD_THRESHOLD", "40"))

# Approximate pricing per 1M tokens (Groq, as reference — for the "cost saved" estimate).
# These are illustrative; document as such in the README/paper since Groq is free-tier here.
MODEL_PRICING = {
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
}

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
