"""Task 10 - Answer generation with citations and document reordering."""

import os

from dotenv import load_dotenv

from .task9_retrieval_pipeline import retrieve


load_dotenv()

TOP_K = 5
TOP_P = 0.9
TEMPERATURE = 0.3
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp pháp luật lao động Việt Nam cho người trẻ.

Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin trong context, không tự bổ sung quy định.
2. Mỗi khẳng định pháp lý phải có trích dẫn nguồn ngay sau nội dung, dạng [tên nguồn].
3. Nếu context không đủ, nói rõ: "Tôi không thể xác minh thông tin này từ nguồn hiện có".
4. Trả lời bằng tiếng Việt, rõ ràng, ngắn gọn và dễ hiểu.
5. Đây là thông tin tham khảo, không thay thế tư vấn pháp lý cho vụ việc cụ thể."""


def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """Place high-value chunks at prompt edges to reduce lost-in-the-middle."""
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")
    if len(chunks) <= 2:
        return list(chunks)
    front = chunks[::2]
    back = chunks[1::2]
    return front + back[::-1]


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with labels that the LLM can cite."""
    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}
        source = metadata.get("source") or f"Source {index}"
        section = metadata.get("section") or metadata.get("title") or ""
        document_type = metadata.get("type", "unknown")
        label = f"Document {index} | Source: {source} | Type: {document_type}"
        if section:
            label += f" | Section: {section}"
        context_parts.append(f"[{label}]\n{chunk.get('content', '').strip()}")
    return "\n\n---\n\n".join(context_parts)


def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    """Run retrieval, reorder evidence, and generate a cited answer.

    If no LLM key is configured or the provider is temporarily unavailable,
    the function returns an extractive cited answer from retrieved evidence so
    the local Task 1-10 pipeline remains usable.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    query = query.strip()
    chunks = retrieve(query, top_k=top_k)
    retrieval_source = chunks[0].get("source", "hybrid") if chunks else "none"

    if not chunks:
        return {
            "answer": "Tôi không thể xác minh thông tin này từ nguồn hiện có.",
            "sources": [],
            "retrieval_source": "none",
            "generation_mode": "no_evidence",
        }

    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return _fallback_response(chunks, retrieval_source, "extractive")

    user_message = (
        f"Context:\n{context}\n\n---\n\n"
        f"Câu hỏi: {query}\n"
        "Hãy trả lời chỉ dựa trên context và trích dẫn đúng tên Source."
    )

    try:
        from openai import OpenAI

        client_options = {
            "api_key": api_key,
            "timeout": 20.0,
            "max_retries": 0,
        }
        if os.getenv("OPENROUTER_API_KEY"):
            client_options["base_url"] = "https://openrouter.ai/api/v1"
        client = OpenAI(**client_options)

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            return _fallback_response(chunks, retrieval_source, "extractive")
        return {
            "answer": answer,
            "sources": chunks,
            "retrieval_source": retrieval_source,
            "generation_mode": "llm",
        }
    except Exception:
        return _fallback_response(chunks, retrieval_source, "extractive")


def _fallback_response(
    chunks: list[dict],
    retrieval_source: str,
    generation_mode: str,
) -> dict:
    """Create a deterministic cited response when the LLM is unavailable."""
    evidence_parts = []
    for chunk in chunks[:2]:
        content = " ".join(chunk.get("content", "").split())
        if not content:
            continue
        source = (chunk.get("metadata") or {}).get("source", "nguồn nội bộ")
        excerpt = content[:500].rstrip()
        if len(content) > 500:
            excerpt += "…"
        evidence_parts.append(f"{excerpt} [{source}]")

    answer = (
        "\n\n".join(evidence_parts)
        if evidence_parts
        else "Tôi không thể xác minh thông tin này từ nguồn hiện có."
    )
    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": retrieval_source,
        "generation_mode": generation_mode,
    }


if __name__ == "__main__":
    question = (
        "Thời gian thử việc tối đa cho vị trí lập trình viên là bao lâu "
        "và lương thử việc tối thiểu bằng bao nhiêu phần trăm?"
    )
    result = generate_with_citation(question)
    print(result["answer"])
    print(
        f"\nSources: {len(result['sources'])} | "
        f"retrieval={result['retrieval_source']} | "
        f"generation={result['generation_mode']}"
    )
