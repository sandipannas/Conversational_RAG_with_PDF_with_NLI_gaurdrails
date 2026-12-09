from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, asdict
from typing import Any

import fitz  # PyMuPDF


@dataclass
class SourceDocument:
    document_id: str
    filename: str
    file_type: str
    raw_bytes: bytes
    text: str
    page_count: int = 0
    warnings: list[str] | None = None


@dataclass
class EvidenceChunk:
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    text: str
    page_number: int | None
    line_start: int | None
    line_end: int | None
    char_start: int
    char_end: int
    bounding_boxes: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def source_label(self) -> str:
        if self.file_type == "pdf":
            return f"{self.filename} · page {self.page_number}"
        if self.line_start == self.line_end:
            return f"{self.filename} · line {self.line_start}"
        return f"{self.filename} · lines {self.line_start}–{self.line_end}"


def _extract_pdf_pages(data: bytes) -> tuple[list[dict[str, Any]], int]:
    """Extract page text and span coordinates, preserving offsets into page text."""
    pages: list[dict[str, Any]] = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page_index, page in enumerate(pdf):
            page_dict = page.get_text("dict", sort=True)
            pieces: list[str] = []
            spans: list[dict[str, Any]] = []
            line_records: list[dict[str, Any]] = []
            cursor = 0
            line_number = 0

            for block in page_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    line_spans = line.get("spans", [])
                    if not line_spans:
                        continue
                    line_text = "".join(span.get("text", "") for span in line_spans)
                    if not line_text.strip():
                        continue
                    line_number += 1
                    line_start = cursor
                    pieces.append(line_text)
                    for span in line_spans:
                        span_text = span.get("text", "")
                        if not span_text:
                            continue
                        span_start = cursor
                        cursor += len(span_text)
                        bbox = [float(value) for value in span.get("bbox", [])]
                        if len(bbox) == 4:
                            spans.append({
                                "start": span_start,
                                "end": cursor,
                                "bbox": bbox,
                            })
                    line_end = cursor
                    line_records.append({
                        "line_number": line_number,
                        "start": line_start,
                        "end": line_end,
                    })
                    pieces.append("\n")
                    cursor += 1

            page_text = "".join(pieces).rstrip("\n")
            pages.append({
                "page_number": page_index + 1,
                "text": page_text,
                "spans": spans,
                "lines": line_records,
            })
        return pages, pdf.page_count


def _decode_text(data: bytes) -> tuple[str, list[str]]:
    warnings: list[str] = []
    try:
        return data.decode("utf-8-sig"), warnings
    except UnicodeDecodeError:
        try:
            text = data.decode("utf-8", errors="replace")
            warnings.append("Some invalid UTF-8 bytes were replaced. Check the extracted text.")
            return text, warnings
        except Exception:
            text = data.decode("latin-1", errors="replace")
            warnings.append("The file was decoded as Latin-1 because UTF-8 decoding failed.")
            return text, warnings


def load_uploaded_document(filename: str, data: bytes) -> tuple[SourceDocument, list[dict[str, Any]]]:
    """Load one uploaded PDF/TXT without writing user filenames to disk."""
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if not data:
        raise ValueError(f"{filename}: file is empty.")

    document_id = str(uuid.uuid4())
    warnings: list[str] = []

    if suffix == "pdf":
        try:
            pages, page_count = _extract_pdf_pages(data)
        except Exception as exc:
            raise ValueError(f"{filename}: could not read PDF ({exc}).") from exc

        if not any(page["text"].strip() for page in pages):
            raise ValueError(
                f"{filename}: no selectable text was found. It may be a scanned PDF; OCR is not enabled in this version."
            )

        document = SourceDocument(
            document_id=document_id,
            filename=filename,
            file_type="pdf",
            raw_bytes=data,
            text="\n".join(page["text"] for page in pages),
            page_count=page_count,
            warnings=warnings,
        )
        return document, pages

    if suffix == "txt":
        text, warnings = _decode_text(data)
        if not text.strip():
            raise ValueError(f"{filename}: the text file is empty or contains no readable text.")
        lines = text.splitlines()
        # Keep a final newline out of the searchable content while retaining real line numbering.
        offsets: list[dict[str, int]] = []
        cursor = 0
        for line_no, line in enumerate(lines, start=1):
            start = cursor
            end = start + len(line)
            offsets.append({"line_number": line_no, "start": start, "end": end})
            cursor = end + 1
        page = {
            "page_number": None,
            "text": "\n".join(lines),
            "spans": [],
            "lines": offsets,
        }
        document = SourceDocument(
            document_id=document_id,
            filename=filename,
            file_type="txt",
            raw_bytes=data,
            text=page["text"],
            page_count=0,
            warnings=warnings,
        )
        return document, [page]

    raise ValueError(f"{filename}: unsupported file type. Upload PDF or TXT files.")


def _line_range(lines: list[dict[str, int]], start: int, end: int) -> tuple[int | None, int | None]:
    hits = [line["line_number"] for line in lines if line["end"] >= start and line["start"] <= end]
    if not hits:
        return None, None
    return min(hits), max(hits)


def _split_offsets(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size.")
    result: list[tuple[int, int]] = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            # Prefer a paragraph/line/sentence boundary near the end of the window.
            candidates = [
                text.rfind("\n", start + int(chunk_size * 0.55), end),
                text.rfind(". ", start + int(chunk_size * 0.55), end),
                text.rfind(" ", start + int(chunk_size * 0.55), end),
            ]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + (1 if text[boundary:boundary + 1] == "\n" else 0)
        left_trim = len(text[start:end]) - len(text[start:end].lstrip())
        right_trimmed = text[start:end].rstrip()
        actual_start = start + left_trim
        actual_end = start + left_trim + len(right_trimmed)
        if actual_end > actual_start:
            result.append((actual_start, actual_end))
        if end >= text_length:
            break
        start = max(start + 1, end - overlap)
    return result


def build_evidence_chunks(
    document: SourceDocument,
    page_records: list[dict[str, Any]],
    chunk_size: int = 1400,
    overlap: int = 180,
) -> list[EvidenceChunk]:
    chunks: list[EvidenceChunk] = []
    for page in page_records:
        page_text = page["text"]
        if not page_text.strip():
            continue
        for start, end in _split_offsets(page_text, chunk_size, overlap):
            chunk_text = page_text[start:end]
            line_start, line_end = _line_range(page["lines"], start, end)
            boxes = [
                span["bbox"]
                for span in page["spans"]
                if span["end"] > start and span["start"] < end
            ]
            chunks.append(EvidenceChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=document.document_id,
                filename=document.filename,
                file_type=document.file_type,
                text=chunk_text,
                page_number=page["page_number"],
                line_start=line_start,
                line_end=line_end,
                char_start=start,
                char_end=end,
                bounding_boxes=boxes,
            ))
    return chunks


def file_fingerprint(filename: str, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"{filename}:{digest}"
