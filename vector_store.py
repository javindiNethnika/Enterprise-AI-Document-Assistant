"""Persistent FAISS inner-product index and JSON passage metadata."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Sequence

import numpy as np

from app.ingestion import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorRecord:
    """Metadata stored alongside a vector in the FAISS index."""

    source: str
    page: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    """A stored passage and its inner-product similarity score."""

    record: VectorRecord
    score: float


class VectorStore:
    """Manage a normalized-vector IndexFlatIP and its persisted metadata."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.data_dir / "index.faiss"
        self.metadata_path = self.data_dir / "metadata.json"
        self._index = None
        self._records: list[VectorRecord] = []
        self._lock = RLock()
        self._load()

    @property
    def count(self) -> int:
        """Return the number of indexed passages."""
        with self._lock:
            return len(self._records)

    def add(self, chunks: Sequence[DocumentChunk], embeddings: np.ndarray) -> None:
        """Add passages and their matching normalized embeddings to the index."""
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding rows must match the number of chunks")
        if not chunks:
            return
        if vectors.shape[1] == 0:
            raise ValueError("Embeddings must have a non-zero dimension")

        with self._lock:
            faiss = self._faiss()
            if self._index is None:
                self._index = faiss.IndexFlatIP(vectors.shape[1])
            elif self._index.d != vectors.shape[1]:
                raise ValueError("Embedding dimension does not match the existing index")

            self._index.add(np.ascontiguousarray(vectors))
            self._records.extend(
                VectorRecord(source=chunk.source, page=chunk.page, text=chunk.text)
                for chunk in chunks
            )
            self._persist()

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return the highest-scoring passages for one query vector."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        with self._lock:
            if self._index is None or not self._records:
                return []
            if query.shape[1] != self._index.d:
                raise ValueError("Query embedding dimension does not match the index")
            scores, indices = self._index.search(query, min(top_k, len(self._records)))
            return [
                SearchResult(record=self._records[int(index)], score=float(score))
                for score, index in zip(scores[0], indices[0])
                if index >= 0
            ]

    def delete_document(self, source: str) -> int:
        """Remove a document's vectors and rebuild the flat index."""
        with self._lock:
            keep_indices = [
                index
                for index, record in enumerate(self._records)
                if record.source != source
            ]
            removed = len(self._records) - len(keep_indices)
            if removed == 0:
                return 0

            if keep_indices:
                vectors = self._index.reconstruct_n(0, len(self._records))
                kept_vectors = np.ascontiguousarray(vectors[keep_indices], dtype=np.float32)
                self._index = self._faiss().IndexFlatIP(kept_vectors.shape[1])
                self._index.add(kept_vectors)
            else:
                self._index = None
                self.index_path.unlink(missing_ok=True)

            self._records = [self._records[index] for index in keep_indices]
            self._persist()
            return removed

    def list_documents(self) -> list[tuple[str, int]]:
        """List indexed document names and passage counts in name order."""
        with self._lock:
            counts = Counter(record.source for record in self._records)
            return sorted(counts.items())

    @staticmethod
    def _faiss():
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "FAISS is required. Install project dependencies with pip install -r requirements.txt."
            ) from exc
        return faiss

    def _load(self) -> None:
        has_index = self.index_path.exists()
        has_metadata = self.metadata_path.exists()
        if not has_index and not has_metadata:
            return
        if has_index != has_metadata:
            raise ValueError("FAISS index and metadata must both exist")

        faiss = self._faiss()
        self._index = faiss.read_index(str(self.index_path))
        data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self._records = [VectorRecord(**item) for item in data]
        if self._index.ntotal != len(self._records):
            raise ValueError("FAISS index and metadata counts do not match")

    def _persist(self) -> None:
        if self._index is not None:
            index_temp = self._temporary_path(".faiss")
            try:
                self._faiss().write_index(self._index, str(index_temp))
                os.replace(index_temp, self.index_path)
            finally:
                index_temp.unlink(missing_ok=True)
        else:
            self.index_path.unlink(missing_ok=True)
        self._persist_metadata()

    def _persist_metadata(self) -> None:
        metadata_temp = self._temporary_path(".json")
        try:
            metadata_temp.write_text(
                json.dumps([asdict(record) for record in self._records], ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(metadata_temp, self.metadata_path)
        finally:
            metadata_temp.unlink(missing_ok=True)

    def _temporary_path(self, suffix: str) -> Path:
        handle = tempfile.NamedTemporaryFile(
            prefix=".index-", suffix=suffix, dir=self.data_dir, delete=False
        )
        handle.close()
        return Path(handle.name)