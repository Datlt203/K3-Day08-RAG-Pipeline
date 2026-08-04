"""Streamlit UI cho University Services RAG Chatbot.

Chạy ứng dụng:
    streamlit run app.py

Role 2 chỉ cần hoàn thiện ``generate_with_citation`` ở Task 10. UI mong đợi
kết quả dạng ``{"answer": str, "sources": list, "retrieval_source": str}``.
"""

import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv


load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Law for young Services Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1050px; padding-top: 2rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
    .hero {
        padding: 1.4rem 1.6rem; border-radius: 18px; margin-bottom: 1.25rem;
        background: linear-gradient(120deg, #183b67 0%, #285f9e 60%, #327b91 100%);
        color: white; box-shadow: 0 8px 24px rgba(24,59,103,.18);
    }
    .hero h1 {font-size: 1.8rem; margin: 0 0 .35rem; color: white;}
    .hero p {margin: 0; opacity: .9;}
    .source-card {
        border-left: 3px solid #2f80a3; padding: .15rem .8rem;
        margin: .7rem 0 1rem; color: inherit;
    }
    .source-meta {font-size: .82rem; opacity: .72; margin-bottom: .35rem;}
    .source-text {font-size: .9rem; line-height: 1.45;}
    </style>
    """,
    unsafe_allow_html=True,
)


SUGGESTIONS = [
    "Thời gian thử việc tối đa đối với công việc yêu cầu trình độ đại học là bao lâu?",
    "Tiền lương trong thời gian thử việc tối thiểu bằng bao nhiêu phần trăm lương chính thức?",
    "Người lao động có được ký hợp đồng lao động với nhiều công ty cùng lúc không?",
    "Người lao động làm việc đủ 12 tháng được nghỉ hằng năm bao nhiêu ngày?",
    "Nếu chưa làm đủ 12 tháng thì số ngày nghỉ hằng năm được tính như thế nào?",
]


def initialize_state() -> None:
    """Khởi tạo dữ liệu hội thoại một lần cho mỗi phiên truy cập."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_query", None)


def normalize_response(response: Any) -> tuple[str, list[dict], str]:
    """Chuẩn hoá output Task 10 và báo lỗi rõ nếu interface bị thay đổi."""
    if not isinstance(response, dict):
        raise TypeError("Task 10 phải trả về một dictionary.")

    answer = str(response.get("answer") or "Tôi chưa tìm thấy câu trả lời phù hợp.")
    sources = response.get("sources") or []
    if not isinstance(sources, list):
        sources = []
    retrieval_source = str(response.get("retrieval_source") or "unknown")
    return answer, sources, retrieval_source


def source_label(source: dict, index: int) -> str:
    metadata = source.get("metadata") or {}
    return str(
        metadata.get("title")
        or metadata.get("source")
        or metadata.get("file_name")
        or f"Tài liệu {index}"
    )


def render_sources(sources: list[dict], retrieval_source: str = "unknown") -> None:
    """Hiển thị evidence mà không phụ thuộc cứng vào một schema metadata."""
    if not sources:
        return

    with st.expander(f"📚 Xem {len(sources)} nguồn tham khảo", expanded=False):
        st.caption(f"Phương thức truy xuất: {retrieval_source}")
        for index, source in enumerate(sources, 1):
            metadata = source.get("metadata") or {}
            label = source_label(source, index)
            doc_type = metadata.get("type") or metadata.get("doc_type") or "document"
            url = metadata.get("url") or metadata.get("source_url")
            raw_score = source.get("score")
            try:
                score_text = f" · relevance {float(raw_score):.3f}"
            except (TypeError, ValueError):
                score_text = ""

            title = f"[{index}] {label}"
            if url:
                title = f'<a href="{url}" target="_blank">{title}</a>'
            preview = str(source.get("content") or "Không có nội dung xem trước.")
            if len(preview) > 500:
                preview = preview[:500].rstrip() + "…"
            st.markdown(
                f"""<div class="source-card">
                <strong>{title}</strong>
                <div class="source-meta">{doc_type}{score_text}</div>
                <div class="source-text">{preview}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def ask_pipeline(query: str, top_k: int) -> tuple[str, list[dict], str]:
    """Điểm tích hợp duy nhất giữa giao diện và RAG pipeline của Role 2."""
    from src.task10_generation import generate_with_citation

    return normalize_response(generate_with_citation(query, top_k=top_k))


initialize_state()

with st.sidebar:
    st.title("🎓 Trợ lí tra cứu luật lao động trẻ")
    st.caption("Trợ lý tra cứu hỏi đáp luật lao động dành cho người trẻ")

    st.divider()
    st.subheader("Câu hỏi gợi ý")
    for index, suggestion in enumerate(SUGGESTIONS):
        if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
            st.session_state.pending_query = suggestion

    st.divider()
    st.subheader("Thiết lập tìm kiếm")
    top_k = st.slider(
        "Số tài liệu tham khảo được sử dụng (Top K)",
        min_value=3,
        max_value=10,
        value=5,
        help=(
            "Chọn số đoạn tài liệu liên quan nhất mà hệ thống lấy để tạo câu trả lời. "
            "Giá trị lớn giúp tăng độ bao phủ nhưng có thể làm câu trả lời chậm hơn."
        ),
    )
    st.caption(f"Hệ thống sẽ sử dụng tối đa **{top_k} đoạn tài liệu** cho mỗi câu hỏi.")
    st.caption("Semantic + BM25 → Reranking → PageIndex fallback")

    st.divider()
    if st.button("🗑️ Xoá cuộc trò chuyện", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_query = None
        st.rerun()
    st.caption("Câu trả lời được tạo từ tài liệu và có thể chưa hoàn toàn chính xác.")

st.markdown(
    """
    <div class="hero">
      <h1>Hỏi đáp tài liệu luật lao động trẻ</h1>
      <p>Tra cứu thông tin của luật .</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info(
        "👋 Hãy nhập câu hỏi bên dưới hoặc chọn một câu hỏi gợi ý ở thanh bên. "
        "Mỗi câu trả lời sẽ kèm các tài liệu đã được hệ thống sử dụng."
    )

for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(
                message.get("sources", []),
                message.get("retrieval_source", "unknown"),
            )

typed_query = st.chat_input("Bạn muốn hỏi gì về luật lao động?")
query = typed_query or st.session_state.pending_query

if query:
    query = query.strip()
    st.session_state.pending_query = None
    if not query:
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Đang tìm tài liệu phù hợp và tổng hợp câu trả lời…"):
            try:
                answer, sources, retrieval_source = ask_pipeline(query, top_k)
            except NotImplementedError:
                answer = (
                    "⚠️ Pipeline đang được nhóm dữ liệu hoàn thiện. Giao diện đã sẵn sàng; "
                    "sau khi Task 9–10 được triển khai, câu trả lời và nguồn sẽ xuất hiện tại đây."
                )
                sources, retrieval_source = [], "not-ready"
            except Exception as error:
                answer = (
                    "❌ Không thể xử lý câu hỏi lúc này. Vui lòng kiểm tra dữ liệu, "
                    f"vector store và API key.\n\nChi tiết kỹ thuật: `{error}`"
                )
                sources, retrieval_source = [], "error"

        st.markdown(answer)
        render_sources(sources, retrieval_source)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "retrieval_source": retrieval_source,
        }
    )
    st.rerun()
