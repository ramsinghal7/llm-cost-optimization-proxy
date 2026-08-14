"""
Semantic cache: stores (query_embedding -> response) pairs.
On a new query, embeds it and searches for the nearest neighbor in the FAISS index.
If cosine similarity >= threshold, treat it as a cache hit and skip the LLM call.
"""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL, CACHE_SIMILARITY_THRESHOLD


class SemanticCache:
    def __init__(self, dim: int = 384, threshold: float = CACHE_SIMILARITY_THRESHOLD):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.dim = dim
        self.threshold = threshold
        # Inner product on normalized vectors == cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.entries = []  # parallel list: {"query": str, "response": str, "model": str}

    def _embed(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)
        return np.array(vec, dtype="float32")

    def lookup(self, query: str):
        if self.index.ntotal == 0:
            return None, 0.0
        query_vec = self._embed(query)
        similarities, indices = self.index.search(query_vec, k=1)
        best_score = float(similarities[0][0])
        best_idx = int(indices[0][0])
        if best_score >= self.threshold and best_idx != -1:
            return self.entries[best_idx], best_score
        return None, best_score

    def insert(self, query: str, response: str, model: str):
        vec = self._embed(query)
        self.index.add(vec)
        self.entries.append({"query": query, "response": response, "model": model})

    def stats(self):
        return {"total_entries": self.index.ntotal, "threshold": self.threshold}
