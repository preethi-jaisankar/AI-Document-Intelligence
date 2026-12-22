from pathlib import Path

from docx import Document

from backend.services.ocr_service import OCRService

from backend.services.scanned_pdf_processor import (
    ScannedPDFProcessor
)


SUPPORTED_FORMATS = {
    ".pdf",
    ".docx",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg"
}


def extract_pdf(file_path):

    processor = ScannedPDFProcessor()

    return processor.extract_document(file_path)


def extract_docx(file_path):

    document = Document(file_path)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
    )

    return [{
        "page": None,
        "text": text,
        "method": "native"
    }]


def extract_txt(file_path):

    text = Path(file_path).read_text(
        encoding="utf-8-sig"
    )

    return [{
        "page": None,
        "text": text,
        "method": "native"
    }]


def extract_image(file_path):

    service = OCRService()

    text = service.extract_image_file(file_path)

    return [{
        "page": 1,
        "text": text,
        "method": "ocr"
    }]


def process_document(file_path):

    path = Path(file_path)

    if not path.is_file():

        raise FileNotFoundError(
            "Document not found."
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:

        raise ValueError(
            "Unsupported file format."
        )

    if extension == ".pdf":

        pages = extract_pdf(path)

    elif extension == ".docx":

        pages = extract_docx(path)

    elif extension == ".txt":

        pages = extract_txt(path)

    else:

        pages = extract_image(path)

    text = "\n".join(
        page["text"]
        for page in pages
    )

    if not text.strip():

        raise ValueError(
            "No readable text found."
        )

    return {
        "filename": path.name,
        "format": extension,
        "word_count": len(text.split()),
        "character_count": len(text),
        "pages": pages,
        "text": text
    }
