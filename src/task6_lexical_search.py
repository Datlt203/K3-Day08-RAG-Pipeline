"""
Task 6 — Lexical Search Module (BM25 + TF-IDF).

Mặc định sử dụng BM25. TF-IDF được implement thêm để so sánh (bonus):
gọi lexical_search(query, method="tfidf").

Cài đặt:
    pip install rank-bm25 scikit-learn

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)

Khác biệt so với TF-IDF:
    - TF-IDF: tf tăng tuyến tính (hoặc log) → document lặp từ khoá nhiều lần
      vẫn tiếp tục tăng điểm không giới hạn.
    - BM25: tf bị "saturate" bởi k1 → lặp từ khoá lần thứ 10 gần như không thêm
      điểm, và b điều chỉnh theo độ dài document. Vì vậy BM25 thường tốt hơn trên
      corpus có độ dài chunk không đồng đều như văn bản pháp luật + tin tức.
"""

import re
import unicodedata
from functools import lru_cache

from .task4_chunking_indexing import (
    CHROMA_DIR,
    COLLECTION_NAME,
    chunk_documents,
    load_documents,
)
from .task5_semantic_search import get_chroma_client

# BM25 hyperparameters
BM25_K1 = 1.5
BM25_B = 0.75

DEFAULT_METHOD = "bm25"

# Token phải có ít nhất 1 ký tự chữ/số; \w trong Python re đã hỗ trợ Unicode nên
# giữ nguyên được chữ tiếng Việt có dấu (ví dụ "quyết", "định").
_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """
    Tokenize văn bản tiếng Việt theo cách đơn giản (word-level).

    Chuẩn hoá NFC trước khi tách: cùng một chữ tiếng Việt có thể được lưu ở dạng
    tổ hợp (e + dấu) hoặc dạng dựng sẵn, nếu không normalize thì "quyết" từ file
    này và "quyết" từ file khác sẽ thành 2 token khác nhau.

    Không dùng word segmentation (underthesea) để tránh phụ thuộc nặng; với BM25
    thì unigram thường đã đủ tốt vì điểm được cộng dồn trên từng token của query.
    """
    if not text:
        return []
    return _TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text).lower())


# =============================================================================
# CORPUS
# =============================================================================


@lru_cache(maxsize=1)
def load_corpus() -> tuple[dict, ...]:
    """
    Load corpus cho lexical search.

    Ưu tiên đọc chunks từ ChromaDB để BM25 chấm điểm trên đúng tập chunk mà
    semantic_search dùng — nếu hai bên khác tập chunk thì bước merge RRF ở Task 9
    sẽ không khớp được document giữa hai nhánh retrieval.

    Fallback: chunk lại từ data/standardized/ nếu chưa chạy Task 4.
    """
    corpus = _load_corpus_from_chroma()
    if corpus:
        return corpus
    return tuple(chunk_documents(load_documents()))


def _load_corpus_from_chroma() -> tuple[dict, ...]:
    if not CHROMA_DIR.exists():
        return ()

    import chromadb

    try:
        client = get_chroma_client()
        collection = client.get_collection(name=COLLECTION_NAME)
        payload = collection.get(include=["documents", "metadatas"])
    except Exception:
        return ()

    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []

    return tuple(
        {"content": document, "metadata": metadata or {}}
        for document, metadata in zip(documents, metadatas)
        if document
    )


# =============================================================================
# BM25 INDEX
# =============================================================================


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [tokenize(doc["content"]) for doc in corpus]

    # BM25Okapi chia cho avgdl nên corpus rỗng sẽ gây ZeroDivisionError.
    if not any(tokenized_corpus):
        return None

    return BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)


@lru_cache(maxsize=1)
def get_bm25_index():
    """Build index một lần rồi tái sử dụng cho các truy vấn tiếp theo."""
    return build_bm25_index(list(load_corpus()))


# =============================================================================
# TF-IDF INDEX
# =============================================================================


def build_tfidf_index(corpus: list[dict]):
    """
    Xây dựng TF-IDF index từ corpus.

    Returns:
        (vectorizer, matrix) hoặc None nếu corpus rỗng.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [doc["content"] for doc in corpus if doc.get("content")]
    if not texts:
        return None

    # Dùng chung tokenize() với BM25 để hai phương pháp so sánh trên cùng một
    # cách tách từ. analyzer="word" + tokenizer custom → bỏ qua preprocessor mặc
    # định của sklearn (vốn strip accent theo ASCII, làm hỏng tiếng Việt).
    vectorizer = TfidfVectorizer(
        analyzer="word",
        tokenizer=tokenize,
        preprocessor=None,
        lowercase=False,
        token_pattern=None,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


@lru_cache(maxsize=1)
def get_tfidf_index():
    return build_tfidf_index(list(load_corpus()))


# =============================================================================
# SEARCH
# =============================================================================


def lexical_search(
    query: str,
    top_k: int = 10,
    method: str = DEFAULT_METHOD,
) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25 (hoặc TF-IDF).

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa
        method: "bm25" (default) hoặc "tfidf"

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score (hoặc cosine similarity với tfidf)
            'metadata': dict
        }
        Sorted by score descending.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k phải là số nguyên dương")
    if method not in ("bm25", "tfidf"):
        raise ValueError("method phải là 'bm25' hoặc 'tfidf'")

    corpus = load_corpus()
    if not corpus:
        return []

    if method == "bm25":
        scores = _bm25_scores(query)
    else:
        scores = _tfidf_scores(query)

    if scores is None:
        return []

    results = []
    for index, score in enumerate(scores):
        # Chỉ giữ document thực sự khớp ít nhất một token của query; score <= 0
        # nghĩa là không khớp gì, đưa vào kết quả chỉ làm nhiễu cho reranking.
        if score <= 0:
            continue
        results.append(
            {
                "content": corpus[index]["content"],
                "score": round(float(score), 4),
                "metadata": corpus[index]["metadata"],
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def _bm25_scores(query: str):
    index = get_bm25_index()
    if index is None:
        return None

    tokens = tokenize(query)
    if not tokens:
        return None

    return index.get_scores(tokens)


def _tfidf_scores(query: str):
    index = get_tfidf_index()
    if index is None:
        return None

    vectorizer, matrix = index
    query_vector = vectorizer.transform([query])

    # TfidfVectorizer đã L2-normalize các row → dot product chính là cosine.
    return (matrix @ query_vector.T).toarray().ravel()


if __name__ == "__main__":
    for search_method in ("bm25", "tfidf"):
        print(f"\n=== {search_method.upper()} ===")
        results = lexical_search(
            "thời gian thử việc tối đa",
            top_k=5,
            method=search_method,
        )
        if not results:
            print("Không có kết quả (kiểm tra corpus / chạy Task 4 trước).")
        for r in results:
            print(f"[{r['score']:.3f}] {r['content'][:100]}...")
