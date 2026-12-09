from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
import numpy as np
import pandas as pd
from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq

from .guarded_api import audit_claims, generate_claim_draft
from .hybrid_retriever import HybridRetriever
from .pdf_ingestion import PDFChunk


def evaluate_pipelines(
    gold_path: Path,
    chunks_path: Path,
    *,
    model_name: str = "openai/gpt-oss-20b",
) -> pd.DataFrame:
    with gold_path.open(encoding="utf-8") as file:
        gold_rows = json.load(file)
    with chunks_path.open(encoding="utf-8") as file:
        chunks = [PDFChunk.model_validate(item) for item in json.load(file)]

    _validate_gold_rows(gold_rows)
    if not chunks:
        raise ValueError("chunks.json must contain at least one PDF chunk")
    retriever = HybridRetriever()
    retriever.index(chunks)
    baseline_collection = chromadb.Client().create_collection(
        name=f"dense_baseline_{uuid4().hex}"
    )
    baseline_collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[{"page_number": chunk.page_number} for chunk in chunks],
        embeddings=np.asarray(
            retriever.embedding_model.encode(
                [chunk.text for chunk in chunks],
                normalize_embeddings=True,
            )
        ).tolist(),
    )
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    llm = ChatGroq(
        groq_api_key=_required_groq_key(),
        model_name=model_name,
        temperature=0,
    )
    from sentence_transformers import CrossEncoder

    nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-base")
    baseline_records: list[dict[str, Any]] = []
    guarded_records: list[dict[str, Any]] = []

    for row in gold_rows:
        baseline_chunks = _query_dense(
            baseline_collection,
            retriever.embedding_model,
            chunks_by_id,
            row["question"],
            top_k=4,
        )
        baseline_draft = (
            generate_claim_draft(row["question"], baseline_chunks, llm)
            if baseline_chunks
            else None
        )
        baseline_answer = (
            " ".join(claim.statement for claim in baseline_draft.claims)
            if baseline_draft and baseline_draft.claims
            else "I don't know based on the provided documents."
        )
        baseline_records.append(
            _record(
                row,
                baseline_chunks,
                baseline_answer,
                [claim.chunk_id for claim in baseline_draft.claims]
                if baseline_draft
                else [],
            )
        )

        results = retriever.query(row["question"], top_k=4)
        retrieved = [result.chunk for result in results]
        draft = generate_claim_draft(row["question"], retrieved, llm) if retrieved else None
        audited = (
            audit_claims(draft, retrieved, nli_model)
            if draft is not None
            else None
        )
        guarded_records.append(
            _record(
                row,
                retrieved,
                audited.answer if audited else "I can't verify an answer from the provided document excerpts.",
                [
                    claim.chunk_id
                    for claim in audited.claims
                    if not claim.flagged
                ]
                if audited
                else [],
            )
        )

    baseline_scores = _ragas_scores(baseline_records, llm, retriever.embedding_model)
    guarded_scores = _ragas_scores(guarded_records, llm, retriever.embedding_model)
    return pd.DataFrame(
        [
            _comparison_row("Unguarded Dense RAG", baseline_records, baseline_scores),
            _comparison_row("NLI-Guarded Hybrid-RAG", guarded_records, guarded_scores),
        ]
    ).set_index("Pipeline")


def _required_groq_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured")
    return key


def _validate_gold_rows(rows: Any) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError("gold_qa.json must contain a non-empty JSON array")
    required = {"question", "ground_truth_answer", "expected_chunk_id", "is_unanswerable"}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"Gold row {index} must include {sorted(required)}")
        if not isinstance(row["is_unanswerable"], bool):
            raise ValueError(f"Gold row {index} is_unanswerable must be boolean")


def _record(
    gold: dict[str, Any],
    chunks: list[PDFChunk],
    answer: str,
    cited_ids: list[str],
) -> dict[str, Any]:
    return {
        "question": gold["question"],
        "ground_truth": gold["ground_truth_answer"],
        "expected_chunk_id": gold["expected_chunk_id"],
        "is_unanswerable": gold["is_unanswerable"],
        "answer": answer,
        "contexts": [chunk.text for chunk in chunks],
        "cited_ids": cited_ids,
    }


def _query_dense(
    collection: Any,
    embedding_model: Any,
    chunks_by_id: dict[str, PDFChunk],
    query: str,
    *,
    top_k: int,
) -> list[PDFChunk]:
    if not chunks_by_id:
        return []
    query_embedding = embedding_model.encode([query], normalize_embeddings=True)[0]
    result = collection.query(
        query_embeddings=[np.asarray(query_embedding).tolist()],
        n_results=min(top_k, len(chunks_by_id)),
        include=["documents"],
    )
    return [chunks_by_id[chunk_id] for chunk_id in result["ids"][0]]


def _ragas_scores(records: list[dict[str, Any]], llm: Any, embeddings: Any) -> dict[str, float]:
    from ragas import evaluate
    from ragas.metrics import context_precision, faithfulness

    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    dataset = Dataset.from_list(
        [
            {
                "question": record["question"],
                "answer": record["answer"],
                "contexts": record["contexts"],
                "ground_truth": record["ground_truth"],
            }
            for record in records
        ]
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, context_precision],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(_SentenceTransformerEmbeddings(embeddings)),
        show_progress=False,
    )
    frame = result.to_pandas()
    return {
        "Faithfulness": float(frame["faithfulness"].mean()),
        "Context Precision": float(frame["context_precision"].mean()),
    }


class _SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model: Any) -> None:
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _comparison_row(
    name: str,
    records: list[dict[str, Any]],
    ragas: dict[str, float],
) -> dict[str, Any]:
    answerable = [record for record in records if not record["is_unanswerable"]]
    unanswerable = [record for record in records if record["is_unanswerable"]]
    citation_recall = (
        sum(
            record["expected_chunk_id"] in record["cited_ids"]
            for record in answerable
        )
        / len(answerable)
        if answerable
        else float("nan")
    )
    refusal_rate = (
        sum(_is_refusal(record["answer"]) for record in unanswerable) / len(unanswerable)
        if unanswerable
        else float("nan")
    )
    return {
        "Pipeline": name,
        "Faithfulness": ragas["Faithfulness"],
        "Context Precision": ragas["Context Precision"],
        "Citation Recall": citation_recall,
        "Hallucination Catch Rate": refusal_rate,
    }


def _is_refusal(answer: str) -> bool:
    return bool(
        re.search(
            r"\b(don't know|cannot answer|can't answer|can't verify|insufficient information)\b",
            answer,
            re.IGNORECASE,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare unguarded and NLI-guarded RAG.")
    parser.add_argument("--gold", type=Path, default=Path("gold_qa.json"))
    parser.add_argument("--chunks", type=Path, required=True, help="JSON array of PDFChunk objects")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    args = parser.parse_args()
    print(evaluate_pipelines(args.gold, args.chunks, model_name=args.model).to_string())


if __name__ == "__main__":
    main()
