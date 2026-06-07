"""
VectorStore — in-memory vector store for memo embeddings.
Supports entity-boosted similarity search: M*_t = g_phi(E_t, M)
"""
import logging
import math
import os
from typing import Optional
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class VectorStore:
    """
    Lightweight in-memory vector store for memo retrieval.
    Uses OpenAI embeddings (or fallback TF-IDF) for similarity search.
    Entity-boosted scoring: score = sim(query, memo) + entity_overlap_bonus
    """

    def __init__(self, config):
        self.config = config
        self._entries: list[dict] = []  # {memo, embedding}
        
        # Initialize local embedding model
        try:
            self._local_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("VectorStore: using local SentenceTransformer embeddings (all-MiniLM-L6-v2)")
        except Exception as e:
            logger.error(f"Failed to load SentenceTransformer: {e}")
            raise


    def embed_memo(self, memo: dict) -> np.ndarray:
        """Create embedding for a memo."""
        text = self._memo_to_text(memo)
        return self._embed(text)

    def add(self, memo: dict, embedding: np.ndarray):
        """Add a memo with its embedding to the store."""
        self._entries.append({
            "memo": memo,
            "embedding": embedding,
        })

    def search(
        self,
        query_entities: list[str],
        query_text: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Retrieve top-K most relevant memos.
        Score = cosine_similarity + entity_overlap_bonus
        """
        if not self._entries:
            return []

        query_embedding = self._embed(self._build_query_text(query_entities, query_text))

        scored = []
        for entry in self._entries:
            sim = cosine_similarity(query_embedding, entry["embedding"])
            entity_bonus = self._entity_overlap_bonus(
                query_entities, entry["memo"]
            )
            score = sim + 0.15 * entity_bonus
            scored.append((score, entry["memo"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [memo for _, memo in scored[:top_k]]
        logger.debug(f"VectorStore: retrieved {len(results)}/{len(self._entries)} memos")
        return results

    def clear(self):
        self._entries = []

    def size(self) -> int:
        return len(self._entries)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _embed(self, text: str) -> np.ndarray:
        """Embed text using OpenAI API or TF-IDF fallback."""
        emb = self._local_model.encode([text], convert_to_numpy=True)
        return emb[0]

    def _openai_embed(self, text: str) -> np.ndarray:
        """Call OpenAI Embeddings API."""
        try:
            response = self._openai_client.embeddings.create(
                model=self.config.embedding_model,
                input=text[:8000],  # Truncate to API limit
            )
            return np.array(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            logger.warning(f"OpenAI embedding failed, using TF-IDF fallback: {e}")
            return self._tfidf_embed(text)

    def _tfidf_embed(self, text: str) -> np.ndarray:
        """
        Simple TF-IDF-inspired bag-of-words embedding (dim=512).
        Deterministic hash-based, no external dependencies.
        """
        import hashlib
        dim = 512
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec
        # TF
        tf: dict[str, int] = {}
        for w in words:
            tf[w] = tf.get(w, 0) + 1
        # Hash each word into a bucket
        for word, freq in tf.items():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            idx = h % dim
            vec[idx] += freq / len(words)
        return vec

    def _memo_to_text(self, memo: dict) -> str:
        """Concatenate memo fields for embedding."""
        parts = [
            memo.get("topic", ""),
            memo.get("summary", ""),
            " ".join(memo.get("key_entities", [])),
            " ".join(memo.get("key_facts", [])),
        ]
        return " ".join(p for p in parts if p)

    def _build_query_text(self, entities: list[str], query: str) -> str:
        """Build enriched query text for embedding."""
        return " ".join(entities) + " " + query

    def _entity_overlap_bonus(self, query_entities: list[str], memo: dict) -> float:
        """Bonus score for entity overlap between query and memo."""
        memo_entities = set(e.lower() for e in memo.get("key_entities", []))
        if not memo_entities or not query_entities:
            return 0.0
        q_set = set(e.lower() for e in query_entities)
        overlap = len(q_set & memo_entities)
        return overlap / max(len(q_set), len(memo_entities))
