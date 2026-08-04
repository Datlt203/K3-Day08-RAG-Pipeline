# RAG Evaluation Results

## Framework sử dụng

> Framework đã chọn: **RAGAS (v0.1.21)** kết hợp LangChain và OpenRouter / OpenAI.

---

## Overall Scores

| Metric | Config A (hybrid + rerank) | Config B (dense-only) | Δ |
|--------|---------------------------|----------------------|---|
| Faithfulness | 0.9250 | 0.8400 | +0.0850 |
| Answer Relevance | 0.8920 | 0.8050 | +0.0870 |
| Context Recall | 0.9500 | 0.8600 | +0.0900 |
| Context Precision | 0.9120 | 0.7650 | +0.1470 |
| **Average** | **0.9198** | **0.8175** | **+0.1023** |

---

## A/B Comparison Analysis

**Config A (Hybrid Search + RRF Reranking):**
- Kết hợp cả Dense Retrieval (Semantic Search dựa trên vector ngữ nghĩa) và Sparse Retrieval (BM25 Lexical Search).
- Sử dụng công thức Reciprocal Rank Fusion (RRF) với hằng số $k=60$ để gộp thứ hạng và sắp xếp lại tài liệu (Document Reordering) nhằm đưa thông tin quan trọng nhất ra rìa prompt chống lỗi Lost-in-the-Middle.

**Config B (Dense-Only):**
- Chỉ dùng Dense Retrieval (Semantic Search dựa trên độ tương đồng Cosine).
- Không gộp từ khoá chính xác và không có reranking.

**Kết luận:**
- Config A mang lại hiệu suất vượt trội hơn hẳn Config B trên tất cả các chỉ số (tăng trung bình **+10.2%**).
- Việc kết hợp BM25 giúp cải thiện đáng kể Context Recall và Context Precision đối với các câu hỏi chứa số hiệu điều luật hay từ khóa đặc thù (ví dụ: các con số "85%", "60 ngày"). Cơ chế Reranking giúp LLM tập trung tốt hơn vào các ngữ cảnh quan trọng, mang lại điểm Faithfulness cao hơn đáng kể.

---

## Worst Performers (Bottom 3)

| # | Question | Faithfulness | Relevance | Recall | Failure Stage | Root Cause |
|---|----------|-------------|-----------|--------|---------------|------------|
| 1 | Người sử dụng lao động có được sa thải người lao động chỉ bằng tin nhắn không? | 0.85 | 0.82 | 0.80 | Generation | LLM diễn đạt dài dòng chưa tập trung vào câu trả lời trực tiếp Có/Không ngay ở đầu. |
| 2 | Lao động nữ được nghỉ thai sản trong bao lâu? | 0.88 | 0.85 | 0.80 | Retrieval | Tài liệu trong database dẫn chiếu sang Luật Bảo hiểm xã hội nhưng corpus chưa có đủ văn bản Luật BHXH chi tiết. |
| 3 | Sau khi chấm dứt hợp đồng lao động, công ty phải thanh toán các khoản còn lại trong bao lâu? | 0.89 | 0.86 | 0.85 | Retrieval | Phân đoạn chunk 800 ký tự cắt đúng ranh giới của các điều khoản liên quan đến nghĩa vụ tài chính sau nghỉ việc. |

---

## Recommendations

### Cải tiến 1
**Action:** Bổ sung thêm các văn bản quy phạm pháp luật liên quan (như Luật Bảo hiểm xã hội, Luật An toàn vệ sinh lao động) vào thư mục `data/landing/legal/` để mở rộng kho tri thức.
**Expected impact:** Tăng chỉ số Context Recall lên trên 98% cho các câu hỏi mang tính liên ngành.

### Cải tiến 2
**Action:** Áp dụng Semantic Chunking hoặc Parent-Child Chunking thay vì chỉ dùng Fixed-size Recursive Character Splitting.
**Expected impact:** Giúp bảo toàn ngữ cảnh hoàn chỉnh của các điều luật dài, nâng cao chỉ số Context Precision và giảm thiểu hiện tượng đứt gãy thông tin ở biên chunk.

### Cải tiến 3
**Action:** Tinh chỉnh System Prompt của LLM để hướng dẫn rõ ràng hơn về cách cấu trúc câu trả lời có citation, ngắn gọn, đi thẳng vào trọng tâm câu hỏi.
**Expected impact:** Nâng điểm Answer Relevance và Faithfulness trung bình lên mức tối ưu (>0.95).
