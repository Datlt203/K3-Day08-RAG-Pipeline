"""Task 8 - PageIndex vectorless retrieval.

When ``PAGEINDEX_API_KEY`` and uploaded document IDs are available, queries use
the PageIndex SDK. On an offline development machine, the same public function
falls back to heading-aware lexical retrieval over standardized Markdown. This
keeps Task 9 operational without pretending that the remote service is online.
"""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv

from .task6_lexical_search import tokenize


load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "").strip()
PROJECT_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = PROJECT_DIR / "data" / "standardized"
LANDING_DIR = PROJECT_DIR / "data" / "landing"
DOCUMENT_IDS_FILE = PROJECT_DIR / ".pageindex_documents.json"


def upload_documents() -> list[dict]:
    """Upload source PDFs to PageIndex and persist returned document IDs.

    This function performs remote writes only when explicitly called and an API
    key exists. Markdown news documents remain available through the local
    structural fallback because the PageIndex upload endpoint accepts PDFs.
    """
    if not PAGEINDEX_API_KEY:
        return []

    from pageindex.client import PageIndexClient

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    uploaded = []
    for pdf_path in sorted(LANDING_DIR.rglob("*.pdf")):
        response = client.submit_document(str(pdf_path))
        document_id = response.get("doc_id") or response.get("id")
        if not document_id:
            continue
        uploaded.append(
            {
                "doc_id": document_id,
                "source": pdf_path.name,
                "path": str(pdf_path),
            }
        )

    if uploaded:
        DOCUMENT_IDS_FILE.write_text(
            json.dumps(uploaded, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return uploaded


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve structured document sections with a PageIndex source marker."""
    if not isinstance(query, str) or not query.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    document_ids = _load_document_ids()
    if PAGEINDEX_API_KEY and document_ids:
        try:
            remote_results = _remote_search(query.strip(), document_ids, top_k)
            if remote_results:
                return remote_results
        except Exception:
            # A fallback path is intentional: remote downtime must not break
            # the end-to-end retrieval pipeline.
            pass

    return _local_structural_search(query.strip(), top_k)


def _load_document_ids() -> list[str]:
    configured = [
        item.strip()
        for item in os.getenv("PAGEINDEX_DOC_IDS", "").split(",")
        if item.strip()
    ]
    if configured:
        return configured
    if not DOCUMENT_IDS_FILE.exists():
        return []

    try:
        payload = json.loads(DOCUMENT_IDS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [
        str(item.get("doc_id"))
        for item in payload
        if isinstance(item, dict) and item.get("doc_id")
    ]


def _remote_search(query: str, document_ids: list[str], top_k: int) -> list[dict]:
    from pageindex.client import PageIndexClient

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    results = []
    for document_id in document_ids:
        submission = client.submit_query(document_id, query)
        retrieval_id = submission.get("retrieval_id") or submission.get("id")
        if not retrieval_id:
            continue

        retrieval = {}
        for _ in range(20):
            retrieval = client.get_retrieval(retrieval_id)
            status = str(retrieval.get("status", "")).lower()
            if status in {"completed", "success", "succeeded"}:
                break
            if status in {"failed", "error"}:
                retrieval = {}
                break
            time.sleep(1)

        for node in retrieval.get("retrieved_nodes", []):
            for group in node.get("relevant_contents", []):
                for item in group:
                    content = item.get("relevant_content", "").strip()
                    if not content:
                        continue
                    results.append(
                        {
                            "content": content,
                            "score": 1.0 / (len(results) + 1),
                            "metadata": {
                                "section": item.get("section_title", ""),
                                "doc_id": document_id,
                            },
                            "source": "pageindex",
                        }
                    )
                    if len(results) >= top_k:
                        return results
    return results[:top_k]


@lru_cache(maxsize=1)
def _load_markdown_sections() -> tuple[dict, ...]:
    """Build a lightweight document tree from Markdown headings."""
    sections = []
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)

    for markdown_path in sorted(STANDARDIZED_DIR.rglob("*.md")):
        text = markdown_path.read_text(encoding="utf-8")
        headings = list(heading_pattern.finditer(text))
        if not headings:
            sections.append(
                {
                    "title": markdown_path.stem,
                    "content": text.strip(),
                    "source": markdown_path.name,
                    "type": markdown_path.parent.name,
                }
            )
            continue

        for index, match in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            body = text[match.end() : end].strip()
            content = f"{match.group(2).strip()}\n{body}".strip()
            if content:
                sections.append(
                    {
                        "title": match.group(2).strip(),
                        "content": content,
                        "source": markdown_path.name,
                        "type": markdown_path.parent.name,
                    }
                )
    return tuple(sections)


def _local_structural_search(query: str, top_k: int) -> list[dict]:
    """Rank Markdown tree sections without embeddings."""
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []

    ranked = []
    for section in _load_markdown_sections():
        title_tokens = set(tokenize(section["title"]))
        content_tokens = set(tokenize(section["content"]))
        title_overlap = len(query_tokens & title_tokens)
        body_overlap = len(query_tokens & content_tokens)
        if title_overlap == 0 and body_overlap == 0:
            continue

        # Heading matches receive extra weight, reflecting document structure.
        score = (2.0 * title_overlap + body_overlap) / (3.0 * len(query_tokens))
        ranked.append(
            {
                "content": section["content"],
                "score": round(min(1.0, score), 4),
                "metadata": {
                    "source": section["source"],
                    "section": section["title"],
                    "type": section["type"],
                    "backend": "local_structural",
                },
                "source": "pageindex",
            }
        )

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


if __name__ == "__main__":
    for result in pageindex_search("thời gian thử việc", top_k=3):
        print(f"[{result['score']:.3f}] {result['content'][:100]}...")
