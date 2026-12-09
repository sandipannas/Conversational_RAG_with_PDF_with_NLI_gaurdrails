from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

from .pdf_ingestion import PDFChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: PDFChunk
    score: float
    rrf_score: float


class HybridRetriever:
    """BM25 and Chroma retrieval merged by RRF, then scored by a cross-encoder."""

    def __init__(
        self,
        *,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "BAAI/bge-reranker-base",
        collection_name: str = "pdf_chunks",
        rrf_k: int = 60,
        client: Any | None = None,
        embedder: Any | None = None,
        reranker: Any | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self._client = client or chromadb.Client()
        self._collection = self._client.get_or_create_collection(collection_name)
        self._embedder = embedder or SentenceTransformer(embedding_model)
        self.embedding_model = self._embedder
        self._reranker = reranker or CrossEncoder(reranker_model)
        self._rrf_k = rrf_k
        self._chunks: dict[str, PDFChunk] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []

    def index(self, chunks: Sequence[PDFChunk]) -> None:
        """Replace the current in-memory BM25 corpus and Chroma collection contents."""
        new_chunks = {chunk.chunk_id: chunk for chunk in chunks}
        if len(new_chunks) != len(chunks):
            raise ValueError("chunk_id values must be unique")

        if self._chunks:
            self._collection.delete(ids=list(self._chunks))
        self._chunks = new_chunks
        self._bm25_ids = list(new_chunks)

        if not new_chunks:
            self._bm25 = None
            return

        documents = [self._chunks[chunk_id].text for chunk_id in self._bm25_ids]
        tokenized = [_tokenize(document) for document in documents]
        self._bm25 = BM25Okapi(tokenized)
        embeddings = self._embedder.encode(documents, normalize_embeddings=True)
        metadata = [
            {"page_number": self._chunks[chunk_id].page_number}
            for chunk_id in self._bm25_ids
        ]
        self._collection.upsert(
            ids=self._bm25_ids,
            documents=documents,
            metadatas=metadata,
            embeddings=np.asarray(embeddings).tolist(),
        )

    def query(
        self,
        query: str,
        *,
        bm25_k: int = 10,
        dense_k: int = 10,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if min(bm25_k, dense_k, top_k) <= 0:
            raise ValueError("bm25_k, dense_k, and top_k must be greater than zero")
        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = _tokenize(query)
        bm25_scores = self._bm25.get_scores(query_tokens)
        bm25_order = np.argsort(-bm25_scores)[: min(bm25_k, len(self._bm25_ids))]

        query_embedding = self._embedder.encode([query], normalize_embeddings=True)[0]
        dense_count = min(dense_k, len(self._chunks))
        dense_result = self._collection.query(
            query_embeddings=[np.asarray(query_embedding).tolist()],
            n_results=dense_count,
            include=["documents"],
        )
        dense_ids = dense_result["ids"][0]

        rrf_scores: dict[str, float] = {}
        for ranked_ids in (
            [self._bm25_ids[index] for index in bm25_order],
            dense_ids,
        ):
            for rank, chunk_id in enumerate(ranked_ids, start=1):
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (
                    self._rrf_k + rank
                )

        candidate_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)
        candidates = [self._chunks[chunk_id] for chunk_id in candidate_ids]
        pairs = [(query, chunk.text) for chunk in candidates]
        raw_scores = np.asarray(self._reranker.predict(pairs))
        if raw_scores.ndim > 1:
            raw_scores = raw_scores[:, 0]

        ranked = sorted(
            zip(candidate_ids, raw_scores.tolist()),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [
            RetrievedChunk(
                chunk=self._chunks[chunk_id],
                score=float(score),
                rrf_score=rrf_scores[chunk_id],
            )
            for chunk_id, score in ranked[:top_k]
        ]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
