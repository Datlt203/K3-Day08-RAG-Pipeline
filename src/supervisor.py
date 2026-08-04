"""Role 1 integration entry point for the complete RAG pipeline.

The supervisor routes a request to either:

- Task 9 retrieval (whose dense and sparse workers run in parallel), or
- Task 10 cited answer generation.

UI code can call ``run_supervisor`` instead of importing individual tasks.
"""

import argparse
import json
from time import perf_counter
from typing import Literal

from .task9_retrieval_pipeline import retrieve
from .task10_generation import generate_with_citation


SupervisorMode = Literal["retrieve", "answer"]


def retrieval_worker(query: str, top_k: int = 5) -> dict:
    """Execute Task 9 and return a stable worker payload."""
    results = retrieve(query, top_k=top_k)
    return {
        "results": results,
        "result_count": len(results),
        "retrieval_source": results[0].get("source", "none") if results else "none",
    }


def generation_worker(query: str, top_k: int = 5) -> dict:
    """Execute Task 10, which internally delegates retrieval to Task 9."""
    return generate_with_citation(query, top_k=top_k)


def run_supervisor(
    query: str,
    top_k: int = 5,
    mode: SupervisorMode = "answer",
) -> dict:
    """Route one request through the integrated Task 5-10 pipeline."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if mode not in {"retrieve", "answer"}:
        raise ValueError("mode must be 'retrieve' or 'answer'")

    started_at = perf_counter()
    if mode == "retrieve":
        payload = retrieval_worker(query.strip(), top_k)
        worker = "task9_retrieval"
    else:
        payload = generation_worker(query.strip(), top_k)
        worker = "task10_generation"

    return {
        "status": "completed",
        "query": query.strip(),
        "mode": mode,
        "worker": worker,
        "elapsed_seconds": round(perf_counter() - started_at, 3),
        **payload,
    }


# Short alias suitable for Streamlit/Chainlit callbacks.
supervise = run_supervisor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the labor-law RAG supervisor")
    parser.add_argument("query", help="Question to process")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--mode",
        choices=("retrieve", "answer"),
        default="answer",
    )
    args = parser.parse_args()
    result = run_supervisor(args.query, top_k=args.top_k, mode=args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
