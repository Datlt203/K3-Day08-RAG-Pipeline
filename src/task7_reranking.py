"""
Task 7 — Reranking Module.

Project:
Trợ lý hỏi đáp luật lao động trẻ

Method:
- Reciprocal Rank Fusion (RRF)

Combine:
- Dense Retrieval (Semantic Search - BAAI/bge-m3)
- Sparse Retrieval (BM25 / TF-IDF)

Formula:

RRF(d) = Σ 1 / (k + rank(d))

Default:
k = 60
"""


from typing import Optional
import math



# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    a: list[float],
    b: list[float]
) -> float:
    """
    Tính cosine similarity giữa 2 vector.
    """

    dot = sum(
        x*y for x, y in zip(a, b)
    )

    norm_a = math.sqrt(
        sum(x*x for x in a)
    )

    norm_b = math.sqrt(
        sum(x*x for x in b)
    )


    if norm_a == 0 or norm_b == 0:
        return 0.0


    return dot / (norm_a * norm_b)



# ============================================================
# CROSS ENCODER (OPTIONAL)
# ============================================================

def rerank_cross_encoder(
    query: str,
    candidates: list[dict],
    top_k: int = 5
) -> list[dict]:

    """
    Optional:
    Không dùng trong pipeline chính.
    """

    raise NotImplementedError(
        "Cross encoder not used. Use RRF for this project."
    )



# ============================================================
# MMR RERANKING
# ============================================================

def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:

    """
    Maximal Marginal Relevance.

    Cân bằng:
    - relevance
    - diversity

    """

    selected = []

    remaining = list(
        range(len(candidates))
    )


    while (
        len(selected) < top_k
        and remaining
    ):

        best_idx = None
        best_score = float("-inf")


        for idx in remaining:

            candidate = candidates[idx]


            relevance = cosine_similarity(
                query_embedding,
                candidate["embedding"]
            )


            diversity = 0


            for selected_idx in selected:

                sim = cosine_similarity(
                    candidate["embedding"],
                    candidates[selected_idx]["embedding"]
                )

                diversity = max(
                    diversity,
                    sim
                )


            mmr_score = (
                lambda_param * relevance
                -
                (1-lambda_param) * diversity
            )


            if mmr_score > best_score:

                best_score = mmr_score
                best_idx = idx



        selected.append(best_idx)

        remaining.remove(best_idx)



    results = []


    for idx in selected:

        item = candidates[idx].copy()

        item["rerank_score"] = cosine_similarity(
            query_embedding,
            item["embedding"]
        )

        results.append(item)


    return results



# ============================================================
# RRF
# ============================================================

def rerank_rrf(
    ranked_lists: list[list[dict]],
    top_k: int = 5,
    k: int = 60
) -> list[dict]:

    """
    Reciprocal Rank Fusion.


    Input:

    [
        semantic_results,
        bm25_results
    ]


    Example:

    semantic:

    1. Điều kiện thử việc
    2. Hợp đồng lao động
    3. Nghỉ phép


    bm25:

    1. Hợp đồng lao động
    2. Nghỉ phép


    Output:

    ranking kết hợp.


    """


    rrf_scores = {}

    document_map = {}



    for ranked_list in ranked_lists:


        for rank, item in enumerate(
            ranked_list,
            start=1
        ):


            # dùng content làm key
            key = item["content"]



            score = 1 / (
                k + rank
            )


            rrf_scores[key] = (
                rrf_scores.get(key,0)
                +
                score
            )



            document_map[key] = item



    # sort theo RRF score

    ranked = sorted(
        rrf_scores.items(),
        key=lambda x:x[1],
        reverse=True
    )



    results = []


    for content, score in ranked[:top_k]:

        item = document_map[content].copy()

        item["score"] = score

        item["rerank_method"] = "RRF"


        results.append(item)



    return results




# ============================================================
# MAIN INTERFACE
# ============================================================


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "rrf"
):

    """
    Unified reranking interface.
    """


    if method == "cross_encoder":

        return rerank_cross_encoder(
            query,
            candidates,
            top_k
        )


    elif method == "mmr":

        raise ValueError(
            "MMR requires query embedding"
        )


    elif method == "rrf":
        if not candidates:
            return []
        if isinstance(candidates[0], list):
            return rerank_rrf(candidates, top_k)
        else:
            return rerank_rrf([candidates], top_k)


    else:

        raise ValueError(
            f"Unknown method {method}"
        )



# ============================================================
# TEST
# ============================================================


if __name__ == "__main__":


    semantic_results = [

        {
            "content":
            "Người lao động được ký hợp đồng lao động xác định thời hạn.",

            "score":0.92,

            "metadata":{
                "source":"luat_lao_dong.md"
            }

        },


        {
            "content":
            "Thời gian thử việc tối đa đối với công việc yêu cầu trình độ cao.",

            "score":0.85,

            "metadata":{
                "source":"bo_luat_lao_dong.md"
            }

        },


    ]



    bm25_results = [

        {
            "content":
            "Thời gian thử việc tối đa đối với công việc yêu cầu trình độ cao.",

            "score":8.5,

            "metadata":{
                "source":"bo_luat_lao_dong.md"
            }

        },


        {
            "content":
            "Người lao động được ký hợp đồng lao động xác định thời hạn.",

            "score":7.8,

            "metadata":{
                "source":"luat_lao_dong.md"
            }

        }

    ]



    results = rerank_rrf(
        [
            semantic_results,
            bm25_results
        ],

        top_k=5
    )



    print(
        "\n===== RRF RESULTS ====="
    )


    for r in results:

        print(
            f"[{r['score']:.5f}]",
            r["content"]
        )