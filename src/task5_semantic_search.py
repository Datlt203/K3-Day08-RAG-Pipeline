"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

from functools import lru_cache

from .task4_chunking_indexing import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


@lru_cache(maxsize=1)
def get_embedding_model():
    """Tải model một lần và tái sử dụng cho các truy vấn tiếp theo."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)


@lru_cache(maxsize=1)
def get_chroma_client():
    """Keep the Chroma client alive while cached collections are in use."""
    import chromadb

    if not CHROMA_DIR.exists():
        raise RuntimeError(
            "ChromaDB is missing. Run: python -m src.task4_chunking_indexing"
        )
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def get_collection():
    """Mở collection đã được Task 4 index trong ChromaDB."""
    import chromadb

    if not CHROMA_DIR.exists():
        raise RuntimeError(
            "Chưa có chroma_db. Hãy chạy Task 4 trước: "
            "python -m src.task4_chunking_indexing"
        )

    client = get_chroma_client()
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Không tìm thấy collection '{COLLECTION_NAME}'. "
            "Hãy chạy lại Task 4 để tạo index."
        ) from exc


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k phải là số nguyên dương")

    collection = get_collection()
    document_count = collection.count()
    if document_count == 0:
        return []

    # Task 4 dùng normalize_embeddings=True; query phải dùng cùng cách để bảo
    # đảm cosine similarity được tính trên cùng không gian vector.
    model = get_embedding_model()
    query_vector = model.encode(
        query.strip(),
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, document_count),
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    output = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        # Chroma cosine distance = 1 - cosine similarity. Clamp về [0, 1]
        # để score có thang đo rõ ràng cho fallback threshold ở Task 9.
        score = min(1.0, max(0.0, 1.0 - float(distance)))
        output.append(
            {
                "content": document or "",
                "score": round(score, 4),
                "metadata": metadata or {},
            }
        )

    output.sort(key=lambda item: item["score"], reverse=True)
    return output[:top_k]


if __name__ == "__main__":
    results = semantic_search("Thời gian thử việc tối đa là bao lâu?", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
