"""Document text extraction and page-aware character chunking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from pypdf import PdfReader

logger = logging.getLogger(__name__)


class DocumentParseError(ValueError):
    """Raised when a supported file cannot be parsed."""


class EmptyDocumentError(ValueError):
    """Raised when a document contains no extractable text."""


@dataclass(frozen=True)
class PageText:
    """Extracted text associated with a one-based document page number."""

    page: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """A text segment with source and page metadata."""

    source: str
    page: int
    text: str


def extract_pages(file_path: Path) -> list[PageText]:
    """Extract text from a PDF or DOCX, retaining available page boundaries."""
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".pdf":
            pages = _extract_pdf(file_path)
        elif suffix == ".docx":
            pages = _extract_docx(file_path)
        else:
            raise DocumentParseError(f"Unsupported file extension: {suffix}")
    except DocumentParseError:
        raise
    except Exception as exc:
        logger.exception("Failed to parse uploaded document %s", file_path.name)
        raise DocumentParseError("The document is corrupted or could not be parsed.") from exc

    pages = [page for page in pages if page.text.strip()]
    if not pages:
        raise EmptyDocumentError(
            "No extractable text was found. Scanned PDFs may require OCR."
        )
    return pages


def _extract_pdf(file_path: Path) -> list[PageText]:
    reader = PdfReader(str(file_path))
    if reader.is_encrypted:
        raise DocumentParseError("Encrypted PDFs are not supported.")
    return [
        PageText(page=index, text=page.extract_text() or "")
        for index, page in enumerate(reader.pages, start=1)
    ]


def _extract_docx(file_path: Path) -> list[PageText]:
    document = Document(str(file_path))
    page_text: dict[int, list[str]] = {1: []}
    page_number = 1

    for block in document.element.body.iterchildren():
        if isinstance(block, CT_P):
            paragraph = Paragraph(block, document)
            segments, page_number = _paragraph_page_segments(block, page_number)
            for page, text in segments:
                page_text.setdefault(page, []).append(text)
            if paragraph.text and not segments:
                page_text.setdefault(page_number, []).append(paragraph.text)
        elif isinstance(block, CT_Tbl):
            table = Table(block, document)
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    page_text.setdefault(page_number, []).append(row_text)

    return [
        PageText(page=page, text="\n".join(parts))
        for page, parts in sorted(page_text.items())
    ]


def _paragraph_page_segments(
    paragraph_element: CT_P, start_page: int
) -> tuple[list[tuple[int, str]], int]:
    segments: list[tuple[int, str]] = []
    buffer: list[str] = []
    page_number = start_page
    page_break_seen = False

    def flush() -> bool:
        text = "".join(buffer).strip()
        buffer.clear()
        if text:
            segments.append((page_number, text))
            return True
        return False

    def advance_page() -> None:
        nonlocal page_number, page_break_seen
        if flush() or not page_break_seen:
            page_number += 1
        page_break_seen = True

    for element in paragraph_element.iter():
        if element.tag == qn("w:t"):
            buffer.append(element.text or "")
        elif element.tag == qn("w:tab"):
            buffer.append("\t")
        elif element.tag == qn("w:br"):
            if element.get(qn("w:type")) == "page":
                advance_page()
            else:
                buffer.append("\n")
        elif element.tag == qn("w:lastRenderedPageBreak"):
            advance_page()

    flush()
    return segments, page_number


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping character windows without an infinite loop."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    normalized_text = text.strip()
    if not normalized_text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized_text):
            break
        start = end - chunk_overlap
    return chunks


def chunk_pages(
    pages: Iterable[PageText],
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    """Chunk each page independently so page citations remain accurate."""
    chunks: list[DocumentChunk] = []
    for page in pages:
        chunks.extend(
            DocumentChunk(source=source, page=page.page, text=text)
            for text in chunk_text(page.text, chunk_size, chunk_overlap)
        )
    return chunks