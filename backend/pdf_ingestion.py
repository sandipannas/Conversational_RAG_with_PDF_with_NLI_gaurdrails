from __future__ import annotations

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pymupdf as fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, ConfigDict, Field


class PDFChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    bbox: tuple[float, float, float, float] | None
    source_name: str | None = None


def ingest_pdf(
    pdf_path: str | Path,
    *,
    source_name: str | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[PDFChunk]:
    """Extract page words and return overlapping character chunks with PDF-point boxes."""
    path = Path(pdf_path)
    document_name = Path(source_name or path.name).name
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[""],
        add_start_index=True,
        strip_whitespace=False,
    )
    chunks: list[PDFChunk] = []

    with fitz.open(path) as pdf:
        for page_index, page in enumerate(pdf):
            words = page.get_text("words", sort=True)
            word_positions: list[tuple[int, int, tuple[float, float, float, float]]] = []
            text_parts: list[str] = []
            cursor = 0

            for word in words:
                token = str(word[4])
                if not token:
                    continue
                if text_parts:
                    text_parts.append(" ")
                    cursor += 1
                start = cursor
                text_parts.append(token)
                cursor += len(token)
                word_positions.append(
                    (start, cursor, (float(word[0]), float(word[1]), float(word[2]), float(word[3])))
                )

            page_text = "".join(text_parts)
            if not page_text:
                continue

            page_doc = Document(page_content=page_text)
            for chunk_index, doc in enumerate(splitter.split_documents([page_doc])):
                start = int(doc.metadata["start_index"])
                end = start + len(doc.page_content)
                overlapping_boxes = [
                    box
                    for word_start, word_end, box in word_positions
                    if word_start < end and word_end > start
                ]
                bbox = None
                if overlapping_boxes:
                    bbox = (
                        min(box[0] for box in overlapping_boxes),
                        min(box[1] for box in overlapping_boxes),
                        max(box[2] for box in overlapping_boxes),
                        max(box[3] for box in overlapping_boxes),
                    )

                stable_id = f"{path.resolve()}:{page_index + 1}:{chunk_index}:{doc.page_content}"
                chunks.append(
                    PDFChunk(
                        chunk_id=str(uuid5(NAMESPACE_URL, stable_id)),
                        text=doc.page_content,
                        page_number=page_index + 1,
                        bbox=bbox,
                        source_name=document_name,
                    )
                )

    return chunks
