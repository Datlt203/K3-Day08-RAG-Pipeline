"""
Task 2 — Crawl bài viết/thông báo về dịch vụ đại học.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài viết từ trang công khai của một trường đại học.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).

Cài đặt:
    pip install crawl4ai
    playwright install chromium   # bắt buộc — pip install crawl4ai KHÔNG tự tải browser binary,
                                   # thiếu bước này sẽ báo lỗi
                                   # "BrowserType.launch: Executable doesn't exist"

Gợi ý chủ đề: thông báo tuyển sinh, sự kiện, dịch vụ thư viện, hỗ trợ sinh viên, học bổng.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"


def setup_directory():
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


# TODO: Điền danh sách URL bài viết cần crawl
ARTICLE_URLS = [
    # Ví dụ (trang công khai RMIT Vietnam):
    "https://thuvienphapluat.vn/phap-luat/huong-dan-lap-hop-dong-lam-viec-xac-dinh-thoi-han-cua-vien-chuc-theo-nghi-dinh-259-tu-0172026-tai-m-282173.html",
    "https://thuvienphapluat.vn/phap-luat/lao-dong-nam-nghi-viec-khi-vo-sinh-con-tien-bhxh-duoc-bao-nhieu-neu-dong-bhxh-tren-muc-luong-15-tri-426336-284007.html",
    "https://thuvienphapluat.vn/phap-luat/nguoi-duoc-tuyen-dung-vao-lam-vien-chuc-phai-dap-ung-yeu-cau-gi-theo-nghi-dinh-2592026ndcp-chi-tiet-283837.html",
    "https://thuvienphapluat.vn/phap-luat/tien-luong-lam-them-gio-lam-viec-vao-ban-dem-vuot-muc-co-duoc-mien-thue-tncn-khong-theo-nghi-dinh-2-135711-283811.html",
    "https://thuvienphapluat.vn/phap-luat/cach-tinh-tro-cap-thoi-viec-nam-2026-nhu-the-nao-tro-cap-thoi-viec-nam-2026-duoc-nhan-bao-nhieu-645449-284055.html",
    "https://thuvienphapluat.vn/phap-luat/tien-luong-lam-them-gio-co-tinh-thue-tncn-khong-2026-quy-dinh-thue-tncn-doi-voi-tien-luong-lam-them-457901-283196.html",
    "https://thuvienphapluat.vn/phap-luat/ho-tro-phap-luat/khi-nao-bi-truy-thu-thue-thu-nhap-ca-nhan-2026-thu-nhap-bao-nhieu-thi-phai-dong-thue-thu-nhap-ca-nh-295400-284094.html",
]


async def crawl_article(url: str) -> dict:
    """
    Crawl một bài viết và trả về dict chứa metadata + content.
    """

    from crawl4ai import AsyncWebCrawler

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url=url
        )

        if not result.success:
            return {
                "url": url,
                "title": "Crawl failed",
                "date_crawled": datetime.now().isoformat(),
                "content_markdown": ""
            }

        return {
            "url": url,
            "title": result.metadata.get(
                "title",
                "Unknown"
            ),
            "date_crawled": datetime.now().isoformat(),
            "content_markdown": result.markdown
        }


async def crawl_all():
    """Crawl toàn bộ bài viết trong ARTICLE_URLS."""
    setup_directory()

    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        article = await crawl_article(url)

        # Lưu file JSON
        filename = f"article_{i:02d}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2))
        print(f"  ✓ Saved: {filepath}")


if __name__ == "__main__":
    if not ARTICLE_URLS:
        print("⚠ Hãy điền ARTICLE_URLS trước khi chạy!")
        print("Gợi ý: tìm trang thông báo/sự kiện trên trang chính thức của trường đại học")
    else:
        asyncio.run(crawl_all())
