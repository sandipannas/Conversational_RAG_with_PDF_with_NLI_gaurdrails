from __future__ import annotations

from itertools import combinations
from typing import Any

from .gemini_client import GeminiService
from .ingestion import EvidenceChunk
from .nli_verifier import NLIVerifier, decision_from_scores
from .vector_store import EvidenceIndex, token_overlap


def _evidence_block(chunks: list[EvidenceChunk], max_chars: int = 1800) -> str:
    parts = []
    for chunk in chunks:
        text = chunk.text.strip()
        if len(text) > max_chars:
            text = text[:max_chars] + " …"
        parts.append(f"[EVIDENCE_ID: {chunk.chunk_id}] [SOURCE: {chunk.source_label}]\n{text}")
    return "\n\n".join(parts)


def answer_question(
    gemini: GeminiService,
    nli: NLIVerifier,
    question: str,
    retrieved: list[tuple[EvidenceChunk, float]],
) -> dict[str, Any]:
    chunks = [chunk for chunk, _ in retrieved]
    if not chunks:
        return {
            "answer": "I could not find relevant passages in the uploaded documents.",
            "claims": [],
            "verification": [],
        }

    prompt = f"""You are a careful document question-answering system.
Answer ONLY using the supplied evidence. Do not use outside knowledge. If the evidence does not contain the answer, say so.
Return JSON with exactly these keys:
- answer: concise answer in plain text
- claims: array of atomic, independently checkable factual claims stated in the answer. Include every factual assertion in the answer. Do not include advice, caveats, or questions as claims.

Do not invent source IDs. The application will independently verify each claim against the evidence.

USER QUESTION:
{question}

DOCUMENT EVIDENCE:
{_evidence_block(chunks)}
"""
    generated = gemini.generate_json(prompt)
    answer = str(generated.get("answer", "I could not generate an answer from the supplied evidence.")).strip()
    raw_claims = generated.get("claims", [])
    claims = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            claim_text = item.get("claim") if isinstance(item, dict) else item
            if isinstance(claim_text, str) and claim_text.strip():
                claims.append(claim_text.strip())

    # Run a distinct decomposition pass over the final answer text. This reduces
    # the risk that a claim is omitted from the same generation that wrote it.
    try:
        decomposition = gemini.generate_json(
            "Extract every explicit factual assertion from the answer below into "
            "short, atomic, independently checkable claims. Preserve names, dates, "
            "numbers, units, and qualifiers. Do not add facts. Return JSON as "
            "{\"claims\": [\"claim 1\", \"claim 2\"]}.\n\n"
            f"ANSWER:\n{answer}"
        )
        decomposed_claims = decomposition.get("claims", [])
        if isinstance(decomposed_claims, list):
            extracted = [str(item).strip() for item in decomposed_claims if str(item).strip()]
            if extracted:
                claims = extracted
    except Exception:
        # Retain the claims returned with the answer if the second pass fails.
        pass

    verification = verify_claims(claims, chunks, nli)
    return {"answer": answer, "claims": claims, "verification": verification, "evidence": chunks}


def verify_claims(
    claims: list[str],
    evidence_chunks: list[EvidenceChunk],
    nli: NLIVerifier,
    threshold: float = 0.70,
) -> list[dict[str, Any]]:
    if not claims:
        return []
    if not evidence_chunks:
        return [{"claim": claim, "status": "insufficient_evidence", "evidence": []} for claim in claims]

    pairs = [(chunk.text, claim) for claim in claims for chunk in evidence_chunks]
    scores = nli.score_pairs(pairs)
    output: list[dict[str, Any]] = []
    cursor = 0
    for claim in claims:
        claim_scores = []
        for chunk in evidence_chunks:
            item_scores = scores[cursor]
            cursor += 1
            claim_scores.append((chunk, item_scores))
        best_entail = max(item[1]["entailment"] for item in claim_scores)
        best_contra = max(item[1]["contradiction"] for item in claim_scores)
        status = decision_from_scores(best_entail, best_contra, threshold)
        ranked = sorted(
            claim_scores,
            key=lambda item: max(item[1]["entailment"], item[1]["contradiction"]),
            reverse=True,
        )[:3]
        evidence = []
        for chunk, item_scores in ranked:
            evidence.append({
                "chunk_id": chunk.chunk_id,
                "source_label": chunk.source_label,
                "text": chunk.text,
                "scores": item_scores,
            })
        output.append({"claim": claim, "status": status, "evidence": evidence})
    return output


def extract_document_claims(
    gemini: GeminiService,
    chunks: list[EvidenceChunk],
    max_chunks: int = 24,
    claims_per_chunk: int = 3,
) -> list[dict[str, Any]]:
    """Extract source claims while retaining the chunk they came from."""
    selected = chunks[:max_chunks]
    extracted: list[dict[str, Any]] = []
    batch_size = 6
    for offset in range(0, len(selected), batch_size):
        batch = selected[offset:offset + batch_size]
        passages = "\n\n".join(
            f"CHUNK_ID: {chunk.chunk_id}\nSOURCE: {chunk.source_label}\nPASSAGE:\n{chunk.text}"
            for chunk in batch
        )
        prompt = f"""Extract up to {claims_per_chunk} concise, atomic, verifiable factual claims from EACH passage.
Only extract what the passage explicitly states. Preserve numbers, dates, names, and qualifiers accurately.
Do not infer, interpret, or add facts. Exclude opinions that cannot be checked and procedural instructions.
Return JSON: {{"claims": [{{"claim": "...", "source_chunk_id": "..."}}]}}.
Every source_chunk_id must exactly match a supplied CHUNK_ID.

PASSAGES:
{passages}
"""
        response = gemini.generate_json(prompt)
        items = response.get("claims", [])
        if isinstance(items, list):
            valid_ids = {chunk.chunk_id for chunk in batch}
            for item in items:
                if not isinstance(item, dict):
                    continue
                claim = item.get("claim")
                source_id = item.get("source_chunk_id")
                if isinstance(claim, str) and claim.strip() and source_id in valid_ids:
                    extracted.append({"claim": claim.strip(), "source_chunk_id": source_id})
    # Deduplicate exact repeated claims, preserving the first known source.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in extracted:
        key = " ".join(item["claim"].lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def audit_document_corpus(
    gemini: GeminiService,
    nli: NLIVerifier,
    index: EvidenceIndex,
    chunks: list[EvidenceChunk],
    max_chunks: int = 24,
    claims_per_chunk: int = 3,
    threshold: float = 0.70,
) -> dict[str, Any]:
    claims = extract_document_claims(gemini, chunks, max_chunks, claims_per_chunk)
    chunk_map = {chunk.chunk_id: chunk for chunk in chunks}

    # Check whether each source claim is corroborated or contradicted elsewhere in the corpus.
    support_pairs: list[tuple[int, EvidenceChunk]] = []
    for claim_index, item in enumerate(claims):
        source_chunk = chunk_map.get(item["source_chunk_id"])
        exclude = {item["source_chunk_id"]}
        # Exclude overlapping chunks from the same page to reduce false corroboration.
        if source_chunk:
            for candidate in chunks:
                if (candidate.document_id == source_chunk.document_id
                        and candidate.page_number == source_chunk.page_number
                        and candidate.chunk_id != source_chunk.chunk_id):
                    if abs(candidate.char_start - source_chunk.char_start) < 350:
                        exclude.add(candidate.chunk_id)
        candidates = index.search(item["claim"], top_k=5, exclude_ids=exclude)
        for candidate, _score in candidates:
            support_pairs.append((claim_index, candidate))

    support_results: dict[int, list[tuple[EvidenceChunk, dict[str, float]]]] = {}
    if support_pairs:
        pair_inputs = [(candidate.text, claims[claim_index]["claim"]) for claim_index, candidate in support_pairs]
        pair_scores = nli.score_pairs(pair_inputs)
        for (claim_index, candidate), item_scores in zip(support_pairs, pair_scores):
            support_results.setdefault(claim_index, []).append((candidate, item_scores))

    corroboration = []
    for claim_index, item in enumerate(claims):
        candidates = support_results.get(claim_index, [])
        best_entail = max((score["entailment"] for _, score in candidates), default=0.0)
        best_contra = max((score["contradiction"] for _, score in candidates), default=0.0)
        status = decision_from_scores(best_entail, best_contra, threshold)
        best = sorted(
            candidates,
            key=lambda pair: max(pair[1]["entailment"], pair[1]["contradiction"]),
            reverse=True,
        )[:2]
        corroboration.append({
            **item,
            "status": status,
            "evidence": [
                {
                    "chunk_id": chunk.chunk_id,
                    "source_label": chunk.source_label,
                    "text": chunk.text,
                    "scores": scores,
                }
                for chunk, scores in best
            ],
        })

    # Compare related source claims to find contradictions across passages/documents.
    pairs_to_check: list[tuple[int, int]] = []
    for first, second in combinations(range(len(claims)), 2):
        a = claims[first]
        b = claims[second]
        if a["source_chunk_id"] == b["source_chunk_id"]:
            continue
        if a["claim"].casefold() == b["claim"].casefold():
            continue
        if token_overlap(a["claim"], b["claim"]) >= 0.22:
            pairs_to_check.append((first, second))
        if len(pairs_to_check) >= 900:
            break

    contradictions = []
    if pairs_to_check:
        claim_pairs = [(claims[first]["claim"], claims[second]["claim"]) for first, second in pairs_to_check]
        pair_scores = nli.score_pairs(claim_pairs)
        for (first, second), scores in zip(pairs_to_check, pair_scores):
            if scores["contradiction"] >= threshold:
                first_chunk = chunk_map.get(claims[first]["source_chunk_id"])
                second_chunk = chunk_map.get(claims[second]["source_chunk_id"])
                contradictions.append({
                    "claim_a": claims[first]["claim"],
                    "claim_b": claims[second]["claim"],
                    "contradiction_score": scores["contradiction"],
                    "source_a": first_chunk.source_label if first_chunk else "Unknown source",
                    "source_b": second_chunk.source_label if second_chunk else "Unknown source",
                    "chunk_id_a": claims[first]["source_chunk_id"],
                    "chunk_id_b": claims[second]["source_chunk_id"],
                })

    return {
        "claims": corroboration,
        "contradictions": contradictions,
        "chunks_examined": min(max_chunks, len(chunks)),
    }


def summarize_documents(
    gemini: GeminiService,
    nli: NLIVerifier,
    chunks: list[EvidenceChunk],
    max_chunks: int = 36,
) -> dict[str, Any]:
    selected = chunks[:max_chunks]
    prompt = f"""Summarize the uploaded documents using only the passages below.
Return JSON with keys:
- summary: a structured but concise summary (use headings and bullets in plain text)
- key_points: array of atomic factual statements that appear in the summary
- evidence_ids: array of chunk IDs that are relevant to the summary
Do not introduce facts that are not in the passages. Every key point should be independently checkable.

PASSAGES:
{_evidence_block(selected, max_chars=1500)}
"""
    result = gemini.generate_json(prompt)
    summary = str(result.get("summary", "No summary was returned.")).strip()
    raw_points = result.get("key_points", [])
    key_points = [str(point).strip() for point in raw_points if str(point).strip()] if isinstance(raw_points, list) else []
    try:
        decomposition = gemini.generate_json(
            "Extract every explicit factual assertion from this summary into atomic, "
            "independently checkable claims. Preserve names, dates, amounts, and qualifiers. "
            "Return JSON: {\"claims\": [\"claim 1\", \"claim 2\"]}.\n\n"
            f"SUMMARY:\n{summary}"
        )
        extracted = decomposition.get("claims", [])
        if isinstance(extracted, list) and extracted:
            key_points = [str(point).strip() for point in extracted if str(point).strip()]
    except Exception:
        pass
    verification = verify_claims(key_points, selected, nli)
    return {"summary": summary, "key_points": key_points, "verification": verification, "evidence": selected}
