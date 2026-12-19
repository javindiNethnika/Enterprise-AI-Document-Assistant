"""Tests for document chunking behavior."""

import pytest
from docx import Document
from pypdf import PdfWriter

from app.ingestion import EmptyDocumentError, PageText, chunk_pages, chunk_text, extract_pages


def test_chunk_text_uses_character_windows_with_overlap() -> None:
    assert chunk_text("abcdefghij", chunk_size=4, chunk_overlap=2) == [
        "abcd",
        "cdef",
        "efgh",
        "ghij",
    ]


def test_chunk_text_returns_empty_list_for_whitespace() -> None:
    assert chunk_text(" \n ", chunk_size=8, chunk_overlap=2) == []


@pytest.mark.parametrize("chunk_size, overlap", [(0, 0), (4, -1), (4, 4), (4, 5)])
def test_chunk_text_rejects_invalid_window_settings(
    chunk_size: int, overlap: int
) -> None:
    with pytest.raises(ValueError):
        chunk_text("some content", chunk_size, overlap)


def test_chunk_pages_keeps_source_and_page_for_each_chunk() -> None:
    chunks = chunk_pages(
        [PageText(page=2, text="abcdefgh")],
        source="handbook.pdf",
        chunk_size=4,
        chunk_overlap=1,
    )

    assert [(chunk.source, chunk.page, chunk.text) for chunk in chunks] == [
        ("handbook.pdf", 2, "abcd"),
        ("handbook.pdf", 2, "defg"),
        ("handbook.pdf", 2, "gh"),
    ]


def test_extract_docx_tracks_standalone_page_breaks(tmp_path) -> None:
    document = Document()
    document.add_paragraph("First page")
    document.add_page_break()
    document.add_paragraph("Second page")
    path = tmp_path / "pages.docx"
    document.save(path)

    pages = extract_pages(path)

    assert [(page.page, page.text.strip()) for page in pages] == [
        (1, "First page"),
        (2, "Second page"),
    ]


def test_extract_pages_rejects_textless_pdf(tmp_path) -> None:
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)

    with pytest.raises(EmptyDocumentError):
        extract_pages(path)