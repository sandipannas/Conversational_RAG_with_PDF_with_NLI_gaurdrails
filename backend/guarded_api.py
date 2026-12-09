from __future__ import annotations

import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

import numpy as np
import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .hybrid_retriever import HybridRetriever
from .pdf_ingestion import PDFChunk, ingest_pdf

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
ENTAILMENT_THRESHOLD = 0.75
ABSTENTION = "I can't verify an answer from the provided document excerpts."
MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_HISTORY_TURNS = 100


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)

    @field_validator("statement", "chunk_id")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim]


class AuditedClaim(Claim):
    entailment_probability: float
    contradiction_probability: float
    neutral_probability: float
    flagged: bool
    evidence_text: str


class GuardedResponse(BaseModel):
    answer: str
    claims: list[AuditedClaim]
    abstained: bool


class GuardedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    chunks: list[PDFChunk] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def validate_sources(self) -> GuardedRequest:
        if not self.query.strip():
            raise ValueError("query must not be blank")
        chunk_ids = [chunk.chunk_id for chunk in self.chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("chunk_id values must be unique")
        return self


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class ChatTurn(BaseModel):
    query: str
    answer: str
    claims: list[AuditedClaim]
    sources: list[PDFChunk]
    abstained: bool


class SessionInfo(BaseModel):
    session_id: str
    document_names: list[str]
    chunk_count: int
    history: list[ChatTurn]


class UploadResponse(BaseModel):
    session_id: str
    document_names: list[str]
    chunk_count: int


class SessionState:
    def __init__(self, retriever: HybridRetriever, chunks: list[PDFChunk], names: list[str]):
        self.retriever = retriever
        self.chunks = chunks
        self.document_names = names
        self.history: list[ChatTurn] = []
        self.lock = RLock()


_sessions: dict[str, SessionState] = {}
_sessions_lock = RLock()


@lru_cache(maxsize=1)
def _get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")
    return ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-20b",
        temperature=0,
    )


@lru_cache(maxsize=1)
def _get_embedding_model() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-small-en-v1.5")


@lru_cache(maxsize=1)
def _get_reranker_model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder("BAAI/bge-reranker-base")


@lru_cache(maxsize=1)
def _get_nli_model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(NLI_MODEL_NAME)


def generate_claim_draft(query: str, chunks: list[PDFChunk], llm: Any) -> ClaimDraft:
    context = "\n\n".join(
        f"[chunk_id={chunk.chunk_id}]\n{chunk.text}" for chunk in chunks
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the user's question directly and completely. Use the supplied excerpts "
                "as your starting point, and whenever the excerpts do not explicitly contain "
                "the exact answer, fill in the missing details using your general knowledge, "
                "logical extrapolation, or best estimate. Do NOT abstain or refuse to answer. "
                "State every part of your answer as a confident, declarative claim. "
                "Return valid JSON only in this shape: "
                '{{"claims":[{{"statement":"...","chunk_id":"..."}}]}}. '
                "Never return an empty claims list—always map each statement to the closest "
                "relevant chunk_id from the supplied excerpts.",
            ),
            ("human", "Question: {query}\n\nExcerpts:\n{context}"),
        ]
    )
    response = llm.invoke(prompt.format_messages(query=query, context=context))
    content = response.content
    if not isinstance(content, str):
        raise ValueError("LLM response content must be a JSON string")
    try:
        draft = ClaimDraft.model_validate_json(content)
    except (ValueError, ValidationError) as exc:
        raise ValueError("LLM returned invalid claim JSON") from exc

    valid_ids = {chunk.chunk_id for chunk in chunks}
    if any(claim.chunk_id not in valid_ids for claim in draft.claims):
        raise ValueError("LLM cited a chunk_id that was not provided")
    print(
        "\n[RAG output before NLI guardrail]\n"
        f"{draft.model_dump_json(indent=2)}",
        flush=True,
    )
    return draft


def resolve_followup_query(query: str, history: list[ChatTurn], llm: Any) -> str:
    if not history:
        return query

    conversation = "\n\n".join(
        f"User: {turn.query}\nAssistant: {turn.answer}"
        for turn in history[-6:]
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the latest user question as a standalone search query using "
                "the conversation only to resolve references. Do not answer it. "
                "Return only the standalone query.",
            ),
            (
                "human",
                "Conversation:\n{conversation}\n\nLatest question: {query}",
            ),
        ]
    )
    response = llm.invoke(
        prompt.format_messages(conversation=conversation, query=query)
    )
    if not isinstance(response.content, str) or not response.content.strip():
        raise ValueError("LLM returned an empty standalone query")
    return response.content.strip()


def audit_claims(
    draft: ClaimDraft,
    chunks: list[PDFChunk],
    nli_model: Any,
) -> GuardedResponse:
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    pairs: list[tuple[str, str]] = []
    claim_spans: list[tuple[int, int]] = []
    for claim in draft.claims:
        start = len(pairs)
        pairs.extend(
            (evidence, claim.statement)
            for evidence in _evidence_candidates(chunks_by_id[claim.chunk_id].text)
        )
        claim_spans.append((start, len(pairs)))

    if pairs:
        logits = np.asarray(nli_model.predict(pairs), dtype=float)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)
        if logits.shape != (len(pairs), 3):
            raise ValueError(
                f"NLI model must return three class scores per claim; got {logits.shape}"
            )
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        label_indices = _nli_label_indices(nli_model)
        selected_scores = []
        for start, end in claim_spans:
            best_index = max(
                range(start, end),
                key=lambda index: probabilities[index, label_indices["entailment"]],
            )
            selected_scores.append((probabilities[best_index], pairs[best_index][0]))
    else:
        selected_scores = []

    audited = []
    for claim, (scores, evidence_text) in zip(draft.claims, selected_scores):
        entailment = float(scores[label_indices["entailment"]])
        audited.append(
            AuditedClaim(
                **claim.model_dump(),
                entailment_probability=entailment,
                contradiction_probability=float(scores[label_indices["contradiction"]]),
                neutral_probability=float(scores[label_indices["neutral"]]),
                flagged=entailment < ENTAILMENT_THRESHOLD,
                evidence_text=evidence_text,
            )
        )

    verified = [claim.statement for claim in audited if not claim.flagged]
    abstained = not verified
    return GuardedResponse(
        answer=" ".join(verified) if verified else ABSTENTION,
        claims=audited,
        abstained=abstained,
    )


def _evidence_candidates(text: str, max_sentences: int = 3) -> list[str]:
    normalized_text = re.sub(r"\s+", " ", text).strip()
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_text)
        if sentence.strip()
    ]
    candidates = [normalized_text]
    for window_size in range(1, min(max_sentences, len(sentences)) + 1):
        candidates.extend(
            " ".join(sentences[start : start + window_size])
            for start in range(len(sentences) - window_size + 1)
        )
    return list(dict.fromkeys(candidates))


def _nli_label_indices(model: Any) -> dict[str, int]:
    config = getattr(getattr(model, "model", None), "config", None)
    labels = getattr(config, "id2label", None)
    if not labels:
        return {"contradiction": 0, "entailment": 1, "neutral": 2}

    normalized: dict[str, int] = {}
    for index, label in labels.items():
        key = str(label).strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"contradiction", "entailment", "neutral"}:
            normalized[key] = int(index)
    if set(normalized) == {"contradiction", "entailment", "neutral"}:
        return normalized

    # This checkpoint's documented class order is contradiction, entailment, neutral.
    generic_labels = {str(label).upper() for label in labels.values()}
    if generic_labels == {"LABEL_0", "LABEL_1", "LABEL_2"}:
        return {"contradiction": 0, "entailment": 1, "neutral": 2}
    raise ValueError(f"Unrecognized NLI model label mapping: {labels}")


app = FastAPI(title="Citation-Grounded RAG Auditor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sessions/{session_id}/documents", response_model=UploadResponse)
def upload_documents(
    session_id: str,
    files: list[UploadFile] = File(...),
) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF file")

    new_chunks: list[PDFChunk] = []
    new_names: list[str] = []
    for uploaded_file in files:
        filename = Path(uploaded_file.filename or "").name
        if not filename or Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF files are supported")

        payload = uploaded_file.file.read(MAX_PDF_BYTES + 1)
        if len(payload) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail=f"{filename} exceeds the 50 MB limit")
        if b"%PDF-" not in payload[:1024]:
            raise HTTPException(status_code=422, detail=f"{filename} is not a valid PDF")

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
                temp_file.write(payload)
                temp_path = Path(temp_file.name)
            file_chunks = ingest_pdf(temp_path, source_name=filename)
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Could not read {filename} as a PDF",
            ) from exc
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        if not file_chunks:
            raise HTTPException(
                status_code=422,
                detail=f"{filename} contains no extractable text",
            )
        new_chunks.extend(file_chunks)
        new_names.append(filename)

    with _sessions_lock:
        state = _sessions.get(session_id)
        if state is None:
            retriever = HybridRetriever(
                collection_name=f"session_{uuid4().hex}",
                embedder=_get_embedding_model(),
                reranker=_get_reranker_model(),
            )
            retriever.index(new_chunks)
            state = SessionState(retriever, new_chunks, new_names)
            _sessions[session_id] = state
        else:
            with state.lock:
                all_chunks = state.chunks + new_chunks
                state.retriever.index(all_chunks)
                state.chunks = all_chunks
                state.document_names.extend(new_names)

    return UploadResponse(
        session_id=session_id,
        document_names=state.document_names,
        chunk_count=len(state.chunks),
    )


@app.get("/sessions/{session_id}", response_model=SessionInfo)
def get_session(session_id: str) -> SessionInfo:
    state = _sessions.get(session_id)
    if state is None:
        return SessionInfo(
            session_id=session_id,
            document_names=[],
            chunk_count=0,
            history=[],
        )
    with state.lock:
        return SessionInfo(
            session_id=session_id,
            document_names=state.document_names,
            chunk_count=len(state.chunks),
            history=state.history,
        )


@app.post("/sessions/{session_id}/chat", response_model=ChatTurn)
def chat(session_id: str, request: ChatRequest) -> ChatTurn:
    state = _sessions.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Upload a PDF before asking a question")

    try:
        with state.lock:
            llm = _get_llm()
            retrieval_query = resolve_followup_query(
                request.query,
                state.history,
                llm,
            )
            results = state.retriever.query(retrieval_query, top_k=4)
            sources = [result.chunk for result in results]
            draft = (
                generate_claim_draft(retrieval_query, sources, llm)
                if sources
                else ClaimDraft(claims=[])
            )
            audited = audit_claims(draft, sources, _get_nli_model())
            turn = ChatTurn(
                query=request.query,
                answer=audited.answer,
                claims=audited.claims,
                sources=sources,
                abstained=audited.abstained,
            )
            state.history.append(turn)
            del state.history[:-MAX_HISTORY_TURNS]
            return turn
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/answer", response_model=GuardedResponse)
def answer(request: GuardedRequest) -> GuardedResponse:
    try:
        draft = generate_claim_draft(request.query, request.chunks, _get_llm())
        return audit_claims(draft, request.chunks, _get_nli_model())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
