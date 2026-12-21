
from pathlib import Path

import fitz
from docx import Document


SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}


def extract_pdf(file_path):
    pages = []

    with fitz.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            pages.append({
                "page": page_number,
                "text": page.get_text()
            })

    return pages


def extract_docx(file_path):
    document = Document(file_path)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
    )

    return [{"page": None, "text": text}]


def extract_txt(file_path):
    text = Path(file_path).read_text(
        encoding="utf-8"
    )

    return [{"page": None, "text": text}]


def process_document(file_path):
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError("Document not found.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported file format.")

    if extension == ".pdf":
        pages = extract_pdf(path)

    elif extension == ".docx":
        pages = extract_docx(path)

    else:
        pages = extract_txt(path)

    text = "\n".join(page["text"] for page in pages)

    if not text.strip():
        raise ValueError("No readable text found.")

    return {
        "filename": path.name,
        "format": extension,
        "word_count": len(text.split()),
        "character_count": len(text),
        "pages": pages,
        "text": text
    }
