from pathlib import Path
import fitz  # PyMuPDF
from docx import Document
from bs4 import BeautifulSoup
from markdownify import markdownify as md

INPUT_DIRS = [
    Path("C:\lab-assignment\Day8-lab-assignment\K3-Day08-RAG-Pipeline\data\landing\legal"),
    Path("C:\lab-assignment\Day8-lab-assignment\K3-Day08-RAG-Pipeline\data\landing\news"),
]

OUTPUT_DIR = Path("data/standardized")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def pdf_to_markdown(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()
        text += "\n\n"

    return text


def docx_to_markdown(docx_path):
    doc = Document(docx_path)
    text = []

    for p in doc.paragraphs:
        text.append(p.text)

    return "\n\n".join(text)


def html_to_markdown(html_path):
    with open(html_path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    return md(str(soup))


for folder in INPUT_DIRS:
    for file in folder.iterdir():

        if file.suffix.lower() == ".pdf":
            content = pdf_to_markdown(file)

        elif file.suffix.lower() == ".docx":
            content = docx_to_markdown(file)

        elif file.suffix.lower() in [".html", ".htm"]:
            content = html_to_markdown(file)

        else:
            continue

        output = OUTPUT_DIR / (file.stem + ".md")

        with open(output, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"✔ {file.name} -> {output.name}")

print("Done.")