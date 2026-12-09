from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from core.auditing import (
    answer_question,
    audit_document_corpus,
    summarize_documents,
)
from core.evidence_viewer import render_pdf_evidence, text_evidence_excerpt
from core.gemini_client import GeminiService
from core.ingestion import (
    EvidenceChunk,
    SourceDocument,
    build_evidence_chunks,
    file_fingerprint,
    load_uploaded_document,
)
from core.nli_verifier import NLIVerifier
from core.vector_store import EmbeddingService, EvidenceIndex


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_TITLE = "AI Auditor with NLI Guardrail"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading the local embedding model…")
def get_embedding_service(model_name: str) -> EmbeddingService:
    return EmbeddingService(model_name)


@st.cache_resource(show_spinner="Connecting to Gemini…")
def get_gemini_service(api_key: str, model_name: str) -> GeminiService:
    return GeminiService(api_key, model_name)


@st.cache_resource(show_spinner="Loading the local NLI model…")
def get_nli_verifier(model_name: str) -> NLIVerifier:
    return NLIVerifier(model_name)


def init_state() -> None:
    defaults = {
        "documents": {},
        "chunks": [],
        "evidence_index": None,
        "processed_fingerprints": [],
        "chat_history": [],
        "last_answer": None,
        "summary_result": None,
        "audit_result": None,
        "selected_evidence_id": None,
        "selected_evidence_kind": "support",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def status_label(status: str) -> tuple[str, str]:
    labels = {
        "supported": ("Supported", "🟢"),
        "contradicted": ("Contradicted", "🔴"),
        "conflicting_evidence": ("Conflicting evidence", "🟠"),
        "insufficient_evidence": ("Insufficient evidence", "🟡"),
    }
    return labels.get(status, (status.replace("_", " ").title(), "⚪"))


def evidence_by_id(chunk_id: str) -> EvidenceChunk | None:
    for chunk in st.session_state.chunks:
        if chunk.chunk_id == chunk_id:
            return chunk
    return None


def open_evidence_button(chunk_id: str, label: str, key: str, kind: str = "support") -> None:
    if st.button(f"Open source: {label}", key=key, use_container_width=False):
        st.session_state.selected_evidence_id = chunk_id
        st.session_state.selected_evidence_kind = kind
        st.toast("Evidence selected. Open the Evidence Viewer tab.")


def display_verification_rows(rows: list[dict[str, Any]], key_prefix: str) -> None:
    if not rows:
        st.info("No separate factual claims were returned for verification.")
        return
    for index, row in enumerate(rows, start=1):
        label, emoji = status_label(row.get("status", "insufficient_evidence"))
        with st.container(border=True):
            st.markdown(f"**Claim {index}:** {row.get('claim', '')}")
            st.markdown(f"{emoji} **{label}**")
            evidence_items = row.get("evidence", [])
            if evidence_items:
                for evidence_index, evidence in enumerate(evidence_items[:3], start=1):
                    scores = evidence.get("scores", {})
                    st.caption(
                        f"{evidence.get('source_label', 'Source')} · "
                        f"entailment {scores.get('entailment', 0):.2f} · "
                        f"contradiction {scores.get('contradiction', 0):.2f}"
                    )
                    st.write(evidence.get("text", ""))
                    if evidence.get("chunk_id"):
                        open_evidence_button(
                            evidence["chunk_id"],
                            evidence.get("source_label", "document passage"),
                            f"{key_prefix}_{index}_{evidence_index}",
                            kind=(
                                "conflict" if scores.get("contradiction", 0) >= max(scores.get("entailment", 0), scores.get("neutral", 0))
                                else "neutral" if scores.get("neutral", 0) >= scores.get("entailment", 0)
                                else "support"
                            ),
                        )
            else:
                st.caption("No matching source passage was available for this claim.")


def process_uploads(uploaded_files: list[Any]) -> None:
    documents: dict[str, SourceDocument] = {}
    all_chunks: list[EvidenceChunk] = []
    fingerprints: list[str] = []
    errors: list[str] = []

    with st.spinner("Extracting text and preserving source locations…"):
        for uploaded in uploaded_files:
            raw_bytes = uploaded.getvalue()
            fingerprint = file_fingerprint(uploaded.name, raw_bytes)
            if fingerprint in fingerprints:
                continue
            try:
                document, pages = load_uploaded_document(uploaded.name, raw_bytes)
                chunks = build_evidence_chunks(document, pages)
                if not chunks:
                    errors.append(f"{uploaded.name}: no usable text chunks were created.")
                    continue
                documents[document.document_id] = document
                all_chunks.extend(chunks)
                fingerprints.append(fingerprint)
                for warning in document.warnings or []:
                    st.warning(f"{uploaded.name}: {warning}")
            except Exception as exc:
                errors.append(str(exc))

    if errors:
        for error in errors:
            st.error(error)

    if not all_chunks:
        st.session_state.documents = {}
        st.session_state.chunks = []
        st.session_state.evidence_index = None
        return

    try:
        embeddings = get_embedding_service(EMBEDDING_MODEL)
        index = EvidenceIndex(embeddings)
        with st.spinner("Creating the searchable evidence index…"):
            index.add_chunks(all_chunks)
        st.session_state.documents = documents
        st.session_state.chunks = all_chunks
        st.session_state.evidence_index = index
        st.session_state.processed_fingerprints = fingerprints
        st.session_state.chat_history = []
        st.session_state.last_answer = None
        st.session_state.summary_result = None
        st.session_state.audit_result = None
        st.success(
            f"Processed {len(documents)} document(s) into {len(all_chunks)} evidence chunks."
        )
    except Exception as exc:
        st.error(f"Could not create the evidence index: {exc}")


def main() -> None:
    init_state()
    st.title("🛡️ AI Auditor with NLI Guardrail")
    st.write(
        "Question-answering, summarization, claim verification, and contradiction detection "
        "with source-linked evidence from uploaded PDF and TXT documents."
    )

    with st.sidebar:
        st.header("Document workspace")
        uploads = st.file_uploader(
            "Upload PDF or TXT documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help="Text-based PDFs are supported. Scanned PDFs need OCR, which is not included yet.",
        )
        if st.button("Process documents", type="primary", use_container_width=True, disabled=not uploads):
            process_uploads(uploads)
        st.divider()
        st.caption("Current local models")
        st.code(f"Embeddings: {EMBEDDING_MODEL}\nNLI: {NLI_MODEL}\nGemini: {GEMINI_MODEL}", language="text")
        st.caption("Documents and Chroma index are kept in this Streamlit session's memory.")

    if not GOOGLE_API_KEY:
        st.warning("Add GOOGLE_API_KEY to backend/.env to enable Gemini features. Document extraction can still be prepared after configuring it.")
    if not st.session_state.chunks:
        st.info("Upload PDF/TXT documents in the sidebar and select **Process documents** to begin.")
        st.markdown("**What this prototype provides:** source-aware PDF/TXT ingestion, retrieval, summaries, claim-level NLI labels, cross-passage contradiction checks, and a page/line evidence viewer.")
        return

    st.caption(
        f"Workspace: {len(st.session_state.documents)} document(s) · "
        f"{len(st.session_state.chunks)} evidence chunk(s)"
    )
    ask_tab, summary_tab, audit_tab, viewer_tab = st.tabs(
        ["💬 Ask documents", "📝 Summarize", "🔎 Audit claims", "📄 Evidence viewer"]
    )

    with ask_tab:
        st.subheader("Ask a question")
        question = st.text_input(
            "Question about your documents",
            placeholder="What does the document say about revenue, dates, obligations, or findings?",
            key="question_input",
        )
        if st.button("Ask and verify", key="ask_button", type="primary", disabled=not GOOGLE_API_KEY or not question.strip()):
            try:
                gemini = get_gemini_service(GOOGLE_API_KEY, GEMINI_MODEL)
                nli = get_nli_verifier(NLI_MODEL)
                matches = st.session_state.evidence_index.search(question, top_k=7)
                with st.spinner("Retrieving passages, generating an answer, and checking its claims…"):
                    result = answer_question(gemini, nli, question, matches)
                st.session_state.last_answer = result
                st.session_state.chat_history.append({"question": question, "result": result})
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")

        for conversation_index, conversation in enumerate(st.session_state.chat_history):
            with st.container(border=True):
                st.markdown(f"**Question:** {conversation['question']}")
                st.markdown("**Answer**")
                st.write(conversation["result"].get("answer", ""))
                st.markdown("**Claim-by-claim NLI verification**")
                display_verification_rows(
                    conversation["result"].get("verification", []),
                    f"qa_{conversation_index}",
                )
                st.markdown("**Retrieved source passages**")
                for evidence_index, chunk in enumerate(conversation["result"].get("evidence", []), start=1):
                    with st.expander(f"{evidence_index}. {chunk.source_label}"):
                        st.write(chunk.text)
                        open_evidence_button(
                            chunk.chunk_id,
                            chunk.source_label,
                            f"qa_source_{conversation_index}_{evidence_index}",
                        )

    with summary_tab:
        st.subheader("Generate a source-grounded summary")
        st.write("The summary's extracted key points are separately checked against the uploaded passages.")
        if st.button("Summarize documents", key="summary_button", disabled=not GOOGLE_API_KEY):
            try:
                gemini = get_gemini_service(GOOGLE_API_KEY, GEMINI_MODEL)
                nli = get_nli_verifier(NLI_MODEL)
                with st.spinner("Summarizing the evidence and verifying key points…"):
                    st.session_state.summary_result = summarize_documents(
                        gemini,
                        nli,
                        st.session_state.chunks,
                        max_chunks=36,
                    )
            except Exception as exc:
                st.error(f"Summarization failed: {exc}")
        summary_result = st.session_state.summary_result
        if summary_result:
            st.markdown(summary_result["summary"])
            st.markdown("#### Key points and verification")
            rows = summary_result.get("verification", [])
            display_verification_rows(rows, "summary")
            st.markdown("#### Summary source passages")
            for idx, chunk in enumerate(summary_result.get("evidence", []), start=1):
                with st.expander(f"{idx}. {chunk.source_label}"):
                    st.write(chunk.text)
                    open_evidence_button(chunk.chunk_id, chunk.source_label, f"summary_evidence_{idx}")

    with audit_tab:
        st.subheader("Audit statements across the uploaded corpus")
        st.write(
            "The auditor extracts factual claims from selected passages, checks whether other passages corroborate them, "
            "and compares related claims for possible contradictions."
        )
        audit_upper_bound = max(2, min(40, len(st.session_state.chunks)))
        max_chunks = st.slider(
            "Maximum passages to inspect",
            min_value=1,
            max_value=audit_upper_bound,
            value=min(20, len(st.session_state.chunks)),
            step=1,
            key="audit_max_chunks",
        )
        if st.button("Run document audit", key="audit_button", type="primary", disabled=not GOOGLE_API_KEY):
            try:
                gemini = get_gemini_service(GOOGLE_API_KEY, GEMINI_MODEL)
                nli = get_nli_verifier(NLI_MODEL)
                with st.spinner("Extracting claims and comparing evidence. This can take a little while…"):
                    st.session_state.audit_result = audit_document_corpus(
                        gemini,
                        nli,
                        st.session_state.evidence_index,
                        st.session_state.chunks,
                        max_chunks=max_chunks,
                    )
            except Exception as exc:
                st.error(f"Document audit failed: {exc}")
        audit_result = st.session_state.audit_result
        if audit_result:
            claims = audit_result.get("claims", [])
            contradictions = audit_result.get("contradictions", [])
            supported = sum(item["status"] == "supported" for item in claims)
            contradicted = sum(item["status"] == "contradicted" for item in claims)
            uncorroborated = sum(item["status"] == "insufficient_evidence" for item in claims)
            st.caption(f"Inspected {audit_result.get('chunks_examined', 0)} passages and extracted {len(claims)} unique claims.")
            metric_cols = st.columns(3)
            metric_cols[0].metric("Corroborated", supported)
            metric_cols[1].metric("Contradicted elsewhere", contradicted)
            metric_cols[2].metric("Not corroborated", uncorroborated)

            st.markdown("#### Possible contradictions")
            if contradictions:
                for idx, item in enumerate(contradictions, start=1):
                    with st.container(border=True):
                        st.markdown(f"**Possible contradiction {idx}** · NLI contradiction score {item['contradiction_score']:.2f}")
                        st.markdown(f"**Statement A:** {item['claim_a']}")
                        st.caption(item["source_a"])
                        open_evidence_button(item["chunk_id_a"], item["source_a"], f"audit_contra_a_{idx}", kind="conflict")
                        st.markdown(f"**Statement B:** {item['claim_b']}")
                        st.caption(item["source_b"])
                        open_evidence_button(item["chunk_id_b"], item["source_b"], f"audit_contra_b_{idx}", kind="conflict")
            else:
                st.info("No likely contradiction passed the current NLI threshold. This does not prove that the documents are consistent.")

            st.markdown("#### Extracted claims and corroboration")
            display_verification_rows(claims, "audit_claim")
            st.caption("‘Not corroborated’ means no sufficiently supporting passage was found elsewhere in the uploaded corpus; it does not prove the statement is false.")

    with viewer_tab:
        st.subheader("Original document evidence")
        all_chunks = st.session_state.chunks
        option_ids = [chunk.chunk_id for chunk in all_chunks]
        option_labels = {
            chunk.chunk_id: f"{chunk.source_label} · {chunk.text[:90].replace(chr(10), ' ')}"
            for chunk in all_chunks
        }
        selected_id = st.session_state.selected_evidence_id
        selected_index = option_ids.index(selected_id) if selected_id in option_ids else 0
        selected_id = st.selectbox(
            "Select an evidence passage",
            options=option_ids,
            index=selected_index,
            format_func=lambda chunk_id: option_labels.get(chunk_id, chunk_id),
            key="viewer_evidence_select",
        )
        st.session_state.selected_evidence_id = selected_id
        selected_chunk = next(chunk for chunk in all_chunks if chunk.chunk_id == selected_id)
        document = st.session_state.documents[selected_chunk.document_id]

        st.markdown(f"**Source:** {selected_chunk.source_label}")
        st.markdown("**Extracted evidence text**")
        st.write(selected_chunk.text)

        if document.file_type == "pdf":
            if selected_chunk.bounding_boxes:
                try:
                    evidence_kind = st.session_state.selected_evidence_kind
                    if evidence_kind == "conflict":
                        highlight_color = (220, 65, 65)
                        highlight_label = "conflicting passage"
                    elif evidence_kind == "neutral":
                        highlight_color = (225, 165, 30)
                        highlight_label = "inconclusive passage"
                    else:
                        highlight_color = (35, 180, 100)
                        highlight_label = "supporting passage"
                    page_image = render_pdf_evidence(
                        document,
                        selected_chunk.page_number or 1,
                        [selected_chunk],
                        highlight_color=highlight_color,
                    )
                    st.image(page_image, caption=f"{document.filename} · page {selected_chunk.page_number} · highlighted {highlight_label}", use_container_width=True)
                    st.caption("Red = conflicting evidence · Green = supporting evidence · Amber = inconclusive evidence.")
                except Exception as exc:
                    st.error(f"Could not render the PDF page: {exc}")
            else:
                st.warning("This PDF passage has no extractable text coordinates, so it cannot be highlighted. The extracted text is shown above.")
            st.caption("PDF page numbers are one-based. Highlight boxes are derived from PyMuPDF text-span coordinates.")
        else:
            st.markdown("**TXT line view**")
            st.code(text_evidence_excerpt(document, selected_chunk), language="text")

    st.divider()
    st.caption(
        "Prototype limitation: NLI labels are model predictions, not proof. Scanned PDFs are not OCR-processed. "
        "Audit quality depends on extraction, retrieval, claim decomposition, and the domain-specific accuracy of the NLI model."
    )


if __name__ == "__main__":
    main()
