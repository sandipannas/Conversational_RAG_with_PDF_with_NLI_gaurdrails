from __future__ import annotations

from io import BytesIO
from typing import Any

import fitz
from PIL import Image, ImageDraw

from .ingestion import EvidenceChunk, SourceDocument


def render_pdf_evidence(
    document: SourceDocument,
    page_number: int,
    chunks: list[EvidenceChunk],
    highlight_color: tuple[int, int, int] = (35, 180, 100),
    scale: float = 1.55,
) -> Image.Image:
    """Render one PDF page and overlay the stored span bounding boxes."""
    if document.file_type != "pdf":
        raise ValueError("PDF evidence rendering requires a PDF source document.")
    with fitz.open(stream=document.raw_bytes, filetype="pdf") as pdf:
        if page_number < 1 or page_number > pdf.page_count:
            raise ValueError(f"Page {page_number} is outside this PDF.")
        page = pdf[page_number - 1]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)

    draw = ImageDraw.Draw(image, "RGBA")
    for chunk in chunks:
        if chunk.page_number != page_number:
            continue
        for box in chunk.bounding_boxes:
            if len(box) != 4:
                continue
            x0, y0, x1, y1 = [float(v) * scale for v in box]
            draw.rectangle(
                [x0, y0, x1, y1],
                fill=(*highlight_color, 75),
                outline=(*highlight_color, 230),
                width=2,
            )
    return image


def text_evidence_excerpt(document: SourceDocument, chunk: EvidenceChunk, context_lines: int = 2) -> str:
    lines = document.text.splitlines()
    if not chunk.line_start:
        return chunk.text
    first = max(1, chunk.line_start - context_lines)
    last = min(len(lines), (chunk.line_end or chunk.line_start) + context_lines)
    output = []
    for number in range(first, last + 1):
        marker = ">" if chunk.line_start <= number <= (chunk.line_end or chunk.line_start) else " "
        output.append(f"{marker} {number:04d} | {lines[number - 1]}")
    return "\n".join(output)
