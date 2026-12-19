"""API tests using lightweight fake models and an isolated FAISS directory."""

from io import BytesIO

import numpy as np
from docx import Document
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.vector_store import VectorStore


class FakeEmbeddings:
    """Return deterministic vectors without loading a model."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def embed_query(self, query: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeGenerator:
    """Return a deterministic grounded answer for API tests."""

    def generate(self, prompt: str) -> str:
        assert "ONLY the information in the context" in prompt
        return "The handbook states the answer [1]."


def make_client(tmp_path, max_upload_size_mb: int = 1) -> TestClient:
    config = Settings(data_dir=tmp_path, max_upload_size_mb=max_upload_size_mb)
    application = create_app(
        config=config,
        embedding_service=FakeEmbeddings(),
        vector_store=VectorStore(tmp_path),
        generator=FakeGenerator(),
    )
    return TestClient(application)


def make_docx() -> bytes:
    document = Document()
    document.add_paragraph("The handbook states that retention is seven years.")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_upload_ask_documents_health_and_delete(tmp_path) -> None:
    client = make_client(tmp_path)
    upload = client.post(
        "/upload",
        files={"file": ("../../handbook.docx", make_docx(), "application/octet-stream")},
    )

    assert upload.status_code == 201
    assert upload.json()["filename"] == "handbook.docx"
    assert upload.json()["chunks_indexed"] == 1

    answer = client.post("/ask", json={"question": "How long is retention?"})
    assert answer.status_code == 200
    assert answer.json()["answer"].endswith("[1].")
    assert answer.json()["citations"][0]["source"] == "handbook.docx"
    assert answer.json()["citations"][0]["page"] == 1
    assert answer.json()["citations"][0]["id"] == 1

    assert client.get("/documents").json() == [
        {"filename": "handbook.docx", "chunks_indexed": 1}
    ]
    assert client.get("/health").json() == {"status": "ok", "vectors": 1}
    assert client.delete("/documents/handbook.docx").json() == {
        "filename": "handbook.docx",
        "chunks_deleted": 1,
    }
    assert client.get("/health").json()["vectors"] == 0
    assert client.delete("/documents/handbook.docx").status_code == 404


def test_ask_without_documents_returns_conflict(tmp_path) -> None:
    response = make_client(tmp_path).post("/ask", json={"question": "Anything?"})

    assert response.status_code == 409


def test_upload_rejects_unsupported_and_corrupt_files(tmp_path) -> None:
    client = make_client(tmp_path)

    unsupported = client.post(
        "/upload", files={"file": ("notes.txt", b"plain text", "text/plain")}
    )
    corrupt = client.post(
        "/upload", files={"file": ("broken.pdf", b"not a PDF", "application/pdf")}
    )

    assert unsupported.status_code == 415
    assert corrupt.status_code == 422


def test_upload_enforces_configured_size_limit(tmp_path) -> None:
    client = make_client(tmp_path, max_upload_size_mb=1)
    response = client.post(
        "/upload",
        files={"file": ("large.docx", b"x" * (1024 * 1024 + 1), "application/octet-stream")},
    )

    assert response.status_code == 413