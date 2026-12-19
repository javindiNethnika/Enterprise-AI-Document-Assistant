"""FastAPI application exposing document upload, retrieval, and health routes."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import Settings, settings
from app.embeddings import EmbeddingService
from app.ingestion import DocumentParseError, EmptyDocumentError, chunk_pages, extract_pages
from app.llm import HuggingFaceGenerator
from app.rag import RAGPipeline, TextGenerator
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    HealthResponse,
    UploadResponse,
)
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def create_app(
    config: Settings | None = None,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    generator: TextGenerator | None = None,
) -> FastAPI:
    """Create the API with optional services for isolated testing."""
    config = config or settings
    vector_store = vector_store or VectorStore(config.data_dir)
    embedding_service = embedding_service or EmbeddingService(config.embedding_model)
    generator = generator or HuggingFaceGenerator(
        config.llm_model,
        max_new_tokens=config.llm_max_new_tokens,
    )
    rag = RAGPipeline(
        embeddings=embedding_service,
        vector_store=vector_store,
        generator=generator,
        default_top_k=config.default_top_k,
    )

    application = FastAPI(
        title="Enterprise AI Document Assistant",
        description="Ask questions about uploaded PDF and DOCX files with source citations.",
        version="1.0.0",
    )

    @application.post("/upload", response_model=UploadResponse, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
        """Extract, chunk, and index one supported document."""
        filename = file.filename or ""
        temporary_path: Path | None = None
        try:
            filename = _sanitize_filename(filename)
            suffix = Path(filename).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=415,
                    detail="Only PDF and DOCX files are supported.",
                )

            max_bytes = config.max_upload_size_mb * 1024 * 1024
            content = await file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded file exceeds the size limit.",
                )

            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=suffix, prefix="upload-", dir=config.data_dir, delete=False
            ) as temporary_file:
                temporary_file.write(content)
                temporary_path = Path(temporary_file.name)

            pages = extract_pages(temporary_path)
            chunks = chunk_pages(
                pages,
                source=filename,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
            if not chunks:
                raise EmptyDocumentError("No extractable text was found in the document.")
            vectors = embedding_service.embed_documents([chunk.text for chunk in chunks])
            vector_store.delete_document(filename)
            vector_store.add(chunks, vectors)
            logger.info("Indexed %d chunks from %s", len(chunks), filename)
            return UploadResponse(filename=filename, chunks_indexed=len(chunks))
        except EmptyDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DocumentParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to index uploaded document %s", filename)
            raise HTTPException(status_code=500, detail="Failed to index the document.") from exc
        finally:
            await file.close()
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @application.post("/ask", response_model=AskResponse)
    async def ask_question(request: AskRequest) -> AskResponse:
        """Answer a question using only the indexed document passages."""
        if vector_store.count == 0:
            raise HTTPException(status_code=409, detail="No documents have been indexed.")
        try:
            return rag.answer(request.question, request.top_k)
        except Exception as exc:
            logger.exception("Question answering failed")
            raise HTTPException(status_code=500, detail="Failed to answer the question.") from exc

    @application.get("/documents", response_model=list[DocumentInfo])
    async def list_documents() -> list[DocumentInfo]:
        """List indexed files and their passage counts."""
        return [
            DocumentInfo(filename=filename, chunks_indexed=count)
            for filename, count in vector_store.list_documents()
        ]

    @application.delete("/documents/{filename}")
    async def delete_document(filename: str) -> dict[str, int | str]:
        """Remove a document and rebuild the vector index without its passages."""
        safe_filename = _sanitize_filename(filename)
        if safe_filename != filename:
            raise HTTPException(status_code=400, detail="Invalid document filename.")
        deleted = vector_store.delete_document(safe_filename)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"filename": safe_filename, "chunks_deleted": deleted}

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Report API status and the number of indexed vectors."""
        return HealthResponse(status="ok", vectors=vector_store.count)

    return application


def _sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an upload name."""
    basename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", basename).strip(" .")
    if safe_name in {"", ".", ".."}:
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    return safe_name


app = create_app()