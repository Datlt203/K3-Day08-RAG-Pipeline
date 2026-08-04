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
    "https://xaydungchinhsach.chinhphu.vn/khao-sat-tinh-hinh-lao-dong-tien-luong-thu-nhap-xay-dung-phuong-an-de-xuat-dieu-chinh-tien-luong-toi-thieu-vung-2026-11926022514221119.htm",
    "https://xaydungchinhsach.chinhphu.vn/thong-tu-003-2025-tt-bnv-huong-dan-thuc-hien-quan-ly-lao-dong-tien-luong-thu-lao-tien-thuong-trong-dnnn-119250506190319666.htm",
    "https://xaydungchinhsach.chinhphu.vn/tu-15-4-bai-bo-11-nghi-dinh-ve-quan-ly-lao-dong-tien-luong-tien-thuong-119250313111222321.htm",
    "https://xaydungchinhsach.chinhphu.vn/tu-15-4-bai-bo-11-nghi-dinh-ve-quan-ly-lao-dong-tien-luong-tien-thuong-119250313111222321.htm",
    "https://xaydungchinhsach.chinhphu.vn/de-xuat-quy-dinh-quan-ly-lao-dong-tien-luong-thu-lao-tien-thuong-trong-doanh-nghiep-nha-nuoc-119250402082337237.htm",
    "https://xaydungchinhsach.chinhphu.vn/de-xuat-quy-dinh-quan-ly-lao-dong-tien-luong-thu-lao-tien-thuong-trong-doanh-nghiep-nha-nuoc-119250402082337237.htm",
    "https://xaydungchinhsach.chinhphu.vn/bo-noi-vu-giup-chinh-phu-thong-nhat-quan-ly-nha-nuoc-ve-lao-dong-tien-luong-va-bhxh-119250224175033355.htm",
]


async def crawl_article(url: str) -> dict:

    from crawl4ai import AsyncWebCrawler

    async with AsyncWebCrawler() as crawler:

        result = await crawler.arun(
            url=url
        )


        print("SUCCESS:", result.success)

        if not result.success:
            print("ERROR:", result.error_message)


        return {
            "url": url,
            "title": result.metadata.get(
                "title",
                "Unknown"
            ),
            "date_crawled": datetime.now().isoformat(),
            "content_markdown": result.markdown or ""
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
        filepath.write_text(
    json.dumps(
        article,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)
        print(f"  ✓ Saved: {filepath}")


if __name__ == "__main__":
    if not ARTICLE_URLS:
        print("⚠ Hãy điền ARTICLE_URLS trước khi chạy!")
        print("Gợi ý: tìm trang thông báo/sự kiện trên trang chính thức của trường đại học")
    else:
        asyncio.run(crawl_all())
