"""Retrieval-augmented answer generation with source citations."""

from __future__ import annotations

from typing import Protocol

from app.embeddings import EmbeddingService
from app.schemas import AskResponse, Citation
from app.vector_store import SearchResult, VectorStore

UNKNOWN_ANSWER = "I don't know based on the provided documents."


class TextGenerator(Protocol):
    """Interface implemented by the model-backed answer generator."""

    def generate(self, prompt: str) -> str:
        """Generate a response for a grounded prompt."""


class RAGPipeline:
    """Retrieve relevant passages, build a grounded prompt, and cite sources."""

    def __init__(
        self,
        embeddings: EmbeddingService,
        vector_store: VectorStore,
        generator: TextGenerator,
        default_top_k: int,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.generator = generator
        self.default_top_k = default_top_k

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        """Return the most similar stored passages for an evaluation or answer."""
        query_vector = self.embeddings.embed_query(question)
        return self.vector_store.search(query_vector, top_k or self.default_top_k)

    def answer(self, question: str, top_k: int | None = None) -> AskResponse:
        """Generate an answer and attach citations to retrieved context passages."""
        results = self.retrieve(question, top_k)
        prompt = self._build_prompt(question, results)
        answer = self.generator.generate(prompt).strip() or UNKNOWN_ANSWER
        citations = [
            Citation(
                id=index,
                source=result.record.source,
                page=result.record.page,
                snippet=self._snippet(result.record.text),
                score=result.score,
            )
            for index, result in enumerate(results, start=1)
        ]
        return AskResponse(answer=answer, citations=citations)

    @staticmethod
    def _build_prompt(question: str, results: list[SearchResult]) -> str:
        context = "\n\n".join(
            f"[{index}] Source: {result.record.source}, page {result.record.page}\n"
            f"{result.record.text}"
            for index, result in enumerate(results, start=1)
        )
        return (
            "Answer the question using ONLY the information in the context below. "
            "If the context does not contain enough information, respond exactly: "
            f'"{UNKNOWN_ANSWER}" Do not use outside knowledge. Cite supporting statements '
            "with the context number in square brackets, such as [1].\n\n"
            f"Context:\n{context or '(no context available)'}\n\n"
            f"Question: {question}\nAnswer:"
        )

    @staticmethod
    def _snippet(text: str, max_chars: int = 320) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= max_chars:
            return normalized
        return normalized[: max_chars - 1].rstrip() + "…"