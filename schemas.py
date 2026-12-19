"""Pydantic models for the public API request and response bodies."""

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Summary of a successfully indexed upload."""

    filename: str
    chunks_indexed: int = Field(ge=0)


class AskRequest(BaseModel):
    """Question and optional retrieval depth for the RAG endpoint."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0)


class Citation(BaseModel):
    """A retrieved source passage supporting an answer."""

    id: int = Field(ge=1)
    source: str
    page: int = Field(ge=1)
    snippet: str
    score: float


class AskResponse(BaseModel):
    """Generated answer with its supporting citations."""

    answer: str
    citations: list[Citation]


class DocumentInfo(BaseModel):
    """Indexed document and the number of stored chunks it contains."""

    filename: str
    chunks_indexed: int = Field(ge=0)


class HealthResponse(BaseModel):
    """Current API status and vector-store size."""

    status: str
    vectors: int = Field(ge=0)