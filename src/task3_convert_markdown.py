import json
from pathlib import Path

from markitdown import MarkItDown


LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def convert_legal_docs():
    """Convert PDF/DOCX files trong data/landing/legal/ sang markdown."""

    legal_dir = LANDING_DIR / "legal"

    output_dir = OUTPUT_DIR / "legal"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    md = MarkItDown()


    if not legal_dir.exists():
        print("Không tìm thấy folder legal")
        return


    for filepath in legal_dir.iterdir():

        if filepath.suffix.lower() in (
            ".pdf",
            ".docx",
            ".doc"
        ):

            print(
                f"Converting legal: {filepath.name}"
            )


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
                f" ✓ Saved: {output_path}"
            )



def convert_news_articles():
    """Convert JSON crawled articles sang markdown."""

    news_dir = LANDING_DIR / "news"

    output_dir = OUTPUT_DIR / "news"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    for filepath in news_dir.iterdir():

        if filepath.suffix.lower() == ".json":

            print(
                f"Converting news: {filepath.name}"
            )


            data = json.loads(
                filepath.read_text(
                    encoding="utf-8"
                )
            )


            header = (
                f"# {data.get('title','Unknown')}\n\n"
                f"**Source:** {data.get('url','N/A')}\n\n"
                f"**Crawled:** {data.get('date_crawled','N/A')}\n\n"
                "---\n\n"
            )


            content = (
                header +
                data.get(
                    "content_markdown",
                    ""
                )
            )


            output_path = (
                output_dir /
                f"{filepath.stem}.md"
            )


            output_path.write_text(
                content,
                encoding="utf-8"
            )


            print(
                f" ✓ Saved: {output_path}"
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