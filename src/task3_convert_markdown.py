import json
from pathlib import Path

from markitdown import MarkItDown


LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def convert_legal_docs():
    """
    Convert PDF/DOCX trong data/landing/legal/
    sang Markdown.
    """

    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not legal_dir.exists():
        print("⚠ Không tìm thấy thư mục legal/")
        return


    md = MarkItDown()


    for filepath in legal_dir.iterdir():

        if filepath.suffix.lower() not in (
            ".pdf",
            ".docx",
            ".doc"
        ):
            continue


        print(
            f"Converting: {filepath.name}"
        )


        try:

            result = md.convert(
                str(filepath)
            )


            output_path = (
                output_dir /
                f"{filepath.stem}.md"
            )


            output_path.write_text(
                result.text_content,
                encoding="utf-8"
            )


            print(
                f"  ✓ Saved: {output_path}"
            )


        except Exception as e:

            print(
                f"  ✗ Failed {filepath.name}: {e}"
            )



def convert_news_articles():
    """
    Convert JSON crawl từ Crawl4AI
    sang Markdown.
    """

    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"


    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    if not news_dir.exists():
        print("⚠ Không tìm thấy thư mục news/")
        return



    for filepath in news_dir.iterdir():


        if filepath.suffix.lower() != ".json":
            continue



        print(
            f"Converting: {filepath.name}"
        )



        try:

            data = json.loads(
                filepath.read_text(
                    encoding="utf-8"
                )
            )


            title = data.get(
                "title",
                "Unknown"
            )


            url = data.get(
                "url",
                "N/A"
            )


            crawl_date = data.get(
                "date_crawled",
                "N/A"
            )


            content = data.get(
                "content_markdown",
                ""
            )


            markdown_content = f"""
# {title}


**Source:** {url}


**Crawled:** {crawl_date}


---

{content}
"""


            output_path = (
                output_dir /
                f"{filepath.stem}.md"
            )


            output_path.write_text(
                markdown_content.strip(),
                encoding="utf-8"
            )


            print(
                f"  ✓ Saved: {output_path}"
            )


        except Exception as e:

            print(
                f"  ✗ Failed {filepath.name}: {e}"
            )



def convert_all():
    """
    Convert toàn bộ dữ liệu.
    """

    print("=" * 50)
    print(
        "Task 3: Convert to Markdown (MarkItDown)"
    )
    print("=" * 50)


    print(
        "\n--- Legal Documents ---"
    )

    convert_legal_docs()



    print(
        "\n--- News Articles ---"
    )

    convert_news_articles()



    print(
        "\n✓ Done!"
    )

    print(
        "Output:",
        OUTPUT_DIR
    )



if __name__ == "__main__":

    convert_all()