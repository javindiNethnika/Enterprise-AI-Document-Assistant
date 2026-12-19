"""Tests for FAISS persistence, search, and document deletion."""

import numpy as np

from app.ingestion import DocumentChunk
from app.vector_store import VectorStore


def test_search_returns_nearest_chunks_and_persists(tmp_path) -> None:
    chunks = [
        DocumentChunk(source="policy.pdf", page=1, text="nearest"),
        DocumentChunk(source="guide.docx", page=3, text="other direction"),
    ]
    store = VectorStore(tmp_path)
    store.add(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    results = store.search(np.array([1.0, 0.0]), top_k=1)

    assert results[0].record.source == "policy.pdf"
    assert results[0].record.page == 1
    assert results[0].record.text == "nearest"
    assert results[0].score == 1.0
    assert VectorStore(tmp_path).count == 2


def test_delete_document_rebuilds_and_persists_index(tmp_path) -> None:
    chunks = [
        DocumentChunk(source="remove.pdf", page=1, text="remove me"),
        DocumentChunk(source="keep.pdf", page=2, text="keep me"),
    ]
    store = VectorStore(tmp_path)
    store.add(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    assert store.delete_document("remove.pdf") == 1
    assert store.count == 1
    assert store.list_documents() == [("keep.pdf", 1)]

    reloaded = VectorStore(tmp_path)
    results = reloaded.search(np.array([0.0, 1.0]), top_k=1)
    assert reloaded.count == 1
    assert results[0].record.source == "keep.pdf"


def test_empty_store_search_and_delete_are_safe(tmp_path) -> None:
    store = VectorStore(tmp_path)

    assert store.search(np.array([1.0, 0.0]), top_k=3) == []
    assert store.delete_document("missing.pdf") == 0