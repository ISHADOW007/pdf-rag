"""Hybrid retrieval: vector search + BM25, merged with RRF, then reranked."""
import re
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from rag import config, llm
from rag.ingest import get_collection

MODES = ("vector", "bm25", "hybrid", "hybrid+rerank")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over all rankings.

    It uses only positions, so BM25 scores and cosine scores never need to be
    put on the same scale.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


@lru_cache
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(config.RERANK_MODEL)


def rerank(query: str, chunks: list[dict]) -> list[dict]:
    """A cross-encoder reads query and chunk together: slower but more accurate."""
    scores = list(_reranker().rerank(query, [c["text"] for c in chunks]))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order]


class Retriever:
    """Search over one indexed document."""

    def __init__(self, doc_id: str):
        self.collection = get_collection(doc_id)
        data = self.collection.get(include=["documents", "metadatas"])
        if not data["ids"]:
            raise ValueError(f"Unknown document id: {doc_id}")
        self.chunks = {
            i: {"id": i, "text": text, "page": meta["page"]}
            for i, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        }
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["text"]) for i in self.ids])

    def vector_search(self, query: str) -> list[str]:
        result = self.collection.query(
            query_embeddings=[llm.embed_query(query)],
            n_results=min(config.CANDIDATES, len(self.ids)),
            include=[],
        )
        return result["ids"][0]

    def bm25_search(self, query: str) -> list[str]:
        words = tokenize(query)
        scores = self.bm25.get_scores(words)
        ranked = sorted(range(len(self.ids)), key=lambda i: scores[i], reverse=True)
        # Drop chunks that share no word with the query.
        matches = [
            self.ids[i] for i in ranked
            if set(words) & self.bm25.doc_freqs[i].keys()
        ]
        return matches[:config.CANDIDATES]

    def search(self, query: str, mode: str = "hybrid+rerank",
               top_k: int = config.TOP_K) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "vector":
            ids = self.vector_search(query)
        elif mode == "bm25":
            ids = self.bm25_search(query)
        else:
            ids = rrf([self.vector_search(query), self.bm25_search(query)])

        chunks = [self.chunks[i] for i in ids[:config.CANDIDATES]]
        if mode == "hybrid+rerank" and chunks:
            chunks = rerank(query, chunks)
        return chunks[:top_k]
