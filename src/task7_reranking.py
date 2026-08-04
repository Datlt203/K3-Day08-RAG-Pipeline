"""Task 7 - Reranking with Reciprocal Rank Fusion (RRF).

The main pipeline combines dense semantic retrieval and sparse BM25 retrieval:

    RRF(d) = sum(1 / (k + rank(d)))

No additional model download is required.
"""

import math
import re


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def rerank_cross_encoder(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Offline reranking fallback based on token overlap and retriever score.

    The selected project method is RRF. This optional interface stays usable
    without downloading a separate cross-encoder model.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    _validate_top_k(top_k)

    query_tokens = set(re.findall(r"\w+", query.casefold(), flags=re.UNICODE))
    ranked = []
    for candidate in candidates:
        item = candidate.copy()
        content_tokens = set(
            re.findall(
                r"\w+",
                item.get("content", "").casefold(),
                flags=re.UNICODE,
            )
        )
        overlap = (
            len(query_tokens & content_tokens) / len(query_tokens)
            if query_tokens
            else 0.0
        )
        original_score = float(item.get("score", 0.0))
        item["score"] = 0.7 * overlap + 0.3 * original_score
        item["rerank_method"] = "offline_overlap"
        ranked.append(item)

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """Rerank embedded candidates with Maximal Marginal Relevance."""
    _validate_top_k(top_k)
    if not 0.0 <= lambda_param <= 1.0:
        raise ValueError("lambda_param must be between 0 and 1")

    selected: list[int] = []
    remaining = [
        index for index, item in enumerate(candidates) if item.get("embedding")
    ]

    while len(selected) < top_k and remaining:
        best_index = max(
            remaining,
            key=lambda index: (
                lambda_param
                * cosine_similarity(
                    query_embedding,
                    candidates[index]["embedding"],
                )
                - (1.0 - lambda_param)
                * max(
                    (
                        cosine_similarity(
                            candidates[index]["embedding"],
                            candidates[selected_index]["embedding"],
                        )
                        for selected_index in selected
                    ),
                    default=0.0,
                )
            ),
        )
        selected.append(best_index)
        remaining.remove(best_index)

    results = []
    for index in selected:
        item = candidates[index].copy()
        item["score"] = cosine_similarity(
            query_embedding,
            item["embedding"],
        )
        item["rerank_method"] = "MMR"
        results.append(item)
    return results


def rerank_rrf(
    ranked_lists: list[list[dict]],
    top_k: int = 5,
    k: int = 60,
) -> list[dict]:
    """Fuse one or more ranked result lists using Reciprocal Rank Fusion."""
    _validate_top_k(top_k)
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")

    rrf_scores: dict[str, float] = {}
    document_map: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            content = item.get("content", "")
            if not content:
                continue
            rrf_scores[content] = rrf_scores.get(content, 0.0) + 1.0 / (k + rank)
            # Preserve the metadata from its highest-ranked occurrence.
            document_map.setdefault(content, item)

    ranked = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)
    results = []
    for content, score in ranked[:top_k]:
        item = document_map[content].copy()
        item["score"] = score
        item["rerank_method"] = "RRF"
        results.append(item)
    return results


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "rrf",
) -> list[dict]:
    """Unified reranking interface for a single candidate list."""
    if not isinstance(query, str) or not query.strip():
        return []
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list")
    _validate_top_k(top_k)

    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    if method == "rrf":
        return rerank_rrf([candidates], top_k=top_k)
    if method == "mmr":
        raise ValueError("MMR requires a query embedding; call rerank_mmr directly")
    raise ValueError(f"Unknown method: {method}")


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")


if __name__ == "__main__":
    semantic_results = [
        {"content": "Điều kiện thử việc", "score": 0.92, "metadata": {}},
        {"content": "Hợp đồng lao động", "score": 0.85, "metadata": {}},
    ]
    bm25_results = [
        {"content": "Hợp đồng lao động", "score": 8.5, "metadata": {}},
        {"content": "Nghỉ phép năm", "score": 7.8, "metadata": {}},
    ]
    for result in rerank_rrf([semantic_results, bm25_results]):
        print(f"[{result['score']:.5f}] {result['content']}")
