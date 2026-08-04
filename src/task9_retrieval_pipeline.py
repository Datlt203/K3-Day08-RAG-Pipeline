"""Task 9 - End-to-end hybrid retrieval pipeline.

Dense and sparse retrieval run in parallel. RRF combines their rankings, while
the fallback decision uses the original dense cosine score (never the much
smaller RRF score).
"""

from concurrent.futures import ThreadPoolExecutor

from .task5_semantic_search import (
    get_chroma_client,
    get_collection,
    get_embedding_model,
    semantic_search,
)
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank_rrf
from .task8_pageindex_vectorless import pageindex_search


SCORE_THRESHOLD = 0.48
DEFAULT_TOP_K = 5
RERANK_METHOD = "rrf"


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """Return hybrid or PageIndex-fallback chunks for a user query."""
    if not isinstance(query, str) or not query.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if isinstance(score_threshold, bool) or not isinstance(
        score_threshold, (int, float)
    ):
        raise ValueError("score_threshold must be numeric")

    query = query.strip()
    candidate_count = max(top_k * 2, top_k)

    # Chroma's embedded Rust client must be initialized on the caller thread.
    # The workers then reuse these cached, long-lived objects safely.
    get_chroma_client()
    get_collection()
    get_embedding_model()

    # SentenceTransformer inference and BM25 lookup are independent workers.
    with ThreadPoolExecutor(max_workers=2) as executor:
        dense_future = executor.submit(semantic_search, query, candidate_count)
        sparse_future = executor.submit(lexical_search, query, candidate_count)
        dense_results = dense_future.result()
        sparse_results = sparse_future.result()

    best_dense_score = (
        float(dense_results[0].get("score", 0.0)) if dense_results else 0.0
    )

    if best_dense_score < float(score_threshold):
        fallback_results = pageindex_search(query, top_k=top_k)
        if fallback_results:
            return [_normalize_result(item, "pageindex") for item in fallback_results][
                :top_k
            ]

    if use_reranking:
        merged = rerank_rrf(
            [dense_results, sparse_results],
            top_k=candidate_count,
        )
    else:
        merged = _deduplicate(dense_results + sparse_results)

    return [_normalize_result(item, "hybrid") for item in merged[:top_k]]


def _deduplicate(candidates: list[dict]) -> list[dict]:
    """Keep first occurrence while preserving source rank order."""
    unique = []
    seen = set()
    for candidate in candidates:
        content = candidate.get("content", "")
        if not content or content in seen:
            continue
        seen.add(content)
        unique.append(candidate)
    return unique


def _normalize_result(item: dict, source: str) -> dict:
    return {
        "content": item.get("content", ""),
        "score": float(item.get("score", 0.0)),
        "metadata": item.get("metadata") or {},
        "source": source,
        **(
            {"rerank_method": item["rerank_method"]}
            if item.get("rerank_method")
            else {}
        ),
    }


if __name__ == "__main__":
    questions = [
        "Thời gian thử việc tối đa là bao lâu?",
        "Lương thử việc tối thiểu bằng bao nhiêu phần trăm?",
        "xyzabc123nonsense",
    ]
    for question in questions:
        print(f"\nQuery: {question}")
        for rank, result in enumerate(retrieve(question, top_k=3), start=1):
            print(
                f"{rank}. [{result['score']:.4f}] "
                f"[{result['source']}] {result['content'][:90]}..."
            )
