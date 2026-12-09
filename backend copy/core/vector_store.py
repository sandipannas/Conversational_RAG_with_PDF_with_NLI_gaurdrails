from __future__ import annotations

import re
import uuid
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from .ingestion import EvidenceChunk


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()


class EvidenceIndex:
    """Session-scoped, in-memory Chroma index. Source metadata stays in app memory."""

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self.embedding_service = embedding_service
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            name=f"auditor_{uuid.uuid4().hex[:20]}",
            metadata={"hnsw:space": "cosine"},
        )
        self.chunk_map: dict[str, EvidenceChunk] = {}

    def add_chunks(self, chunks: list[EvidenceChunk]) -> None:
        if not chunks:
            raise ValueError("No document text chunks were created.")
        ids = [chunk.chunk_id for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.encode(texts)
        metadatas = [
            {
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "file_type": chunk.file_type,
                "page_number": int(chunk.page_number or 0),
                "line_start": int(chunk.line_start or 0),
                "line_end": int(chunk.line_end or 0),
            }
            for chunk in chunks
        ]
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self.chunk_map.update({chunk.chunk_id: chunk for chunk in chunks})

    def search(self, query: str, top_k: int = 6, exclude_ids: set[str] | None = None) -> list[tuple[EvidenceChunk, float]]:
        if not query.strip() or self.collection.count() == 0:
            return []
        query_vector = self.embedding_service.encode([query])[0]
        count = min(max(top_k * 3, top_k), self.collection.count())
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=count,
            include=["distances"],
        )
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        matches: list[tuple[EvidenceChunk, float]] = []
        excluded = exclude_ids or set()
        for chunk_id, distance in zip(ids, distances):
            if chunk_id in excluded:
                continue
            chunk = self.chunk_map.get(chunk_id)
            if chunk is not None:
                # Chroma cosine distance is lower-is-better. Convert to a simple similarity estimate.
                matches.append((chunk, float(1.0 - distance)))
            if len(matches) >= top_k:
                break
        return matches

    def all_chunks(self) -> list[EvidenceChunk]:
        return list(self.chunk_map.values())


def token_overlap(a: str, b: str) -> float:
    stop_words = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "by", "with",
        "is", "was", "were", "are", "be", "been", "as", "at", "from", "that", "this",
        "it", "its", "their", "they", "he", "she", "we", "you", "not", "than", "then",
    }
    words_a = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if len(w) > 2 and w not in stop_words}
    words_b = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if len(w) > 2 and w not in stop_words}
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / min(len(words_a), len(words_b))
