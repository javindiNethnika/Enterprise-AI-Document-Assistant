"""Evaluate document retrieval against expected source and page labels."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationCase:
    """One retrieval question and its expected citation target."""

    question: str
    expected_source: str
    expected_page: int


def load_dataset(path: Path) -> list[EvaluationCase]:
    """Load and validate a JSON list of retrieval evaluation cases."""
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Evaluation data must be a non-empty JSON list")

    cases: list[EvaluationCase] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Evaluation item {index} must be an object")
        try:
            question = item["question"]
            source = item["expected_source"]
            page = item["expected_page"]
        except KeyError as exc:
            raise ValueError(f"Evaluation item {index} is missing {exc.args[0]}") from exc
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Evaluation item {index} has an invalid question")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Evaluation item {index} has an invalid expected_source")
        if not isinstance(page, int) or page < 1:
            raise ValueError(f"Evaluation item {index} has an invalid expected_page")
        cases.append(EvaluationCase(question, source, page))
    return cases


def evaluate_retrieval(
    cases: list[EvaluationCase],
    embeddings: EmbeddingService,
    vector_store: VectorStore,
    top_k: int,
) -> dict[str, float]:
    """Calculate hit@1, hit@3, and hit@k for expected source/page pairs."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not cases:
        raise ValueError("At least one evaluation case is required")

    hits = {"hit@1": 0, "hit@3": 0, f"hit@{top_k}": 0}
    search_depth = max(3, top_k)
    for case in cases:
        query = embeddings.embed_query(case.question)
        results = vector_store.search(query, search_depth)
        expected = (case.expected_source, case.expected_page)
        ranked = [(result.record.source, result.record.page) for result in results]
        if expected in ranked[:1]:
            hits["hit@1"] += 1
        if expected in ranked[:3]:
            hits["hit@3"] += 1
        if expected in ranked[:top_k]:
            hits[f"hit@{top_k}"] += 1

    return {metric: count / len(cases) for metric, count in hits.items()}


def main() -> None:
    """Load evaluation data, run retrieval, and report ranking metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSON file with expected source/page labels")
    parser.add_argument("--top-k", type=int, default=settings.default_top_k)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")
    if not args.dataset.is_file():
        parser.error(f"Dataset does not exist: {args.dataset}")

    try:
        cases = load_dataset(args.dataset)
        store = VectorStore(settings.data_dir)
        if store.count == 0:
            raise ValueError("No document vectors are indexed. Upload documents first.")
        metrics = evaluate_retrieval(
            cases,
            EmbeddingService(settings.embedding_model),
            store,
            args.top_k,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    logger.info("Evaluated %d questions", len(cases))
    for metric, score in metrics.items():
        logger.info("%s: %.1f%%", metric, score * 100)


if __name__ == "__main__":
    main()