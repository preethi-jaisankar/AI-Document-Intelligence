import pytest
import pymupdf

from PIL import Image

from backend.services.document_processor import (
    process_document,
    SUPPORTED_FORMATS
)

from backend.services.ocr_service import OCRService


def test_supported_image_formats():

    assert ".png" in SUPPORTED_FORMATS
    assert ".jpg" in SUPPORTED_FORMATS
    assert ".jpeg" in SUPPORTED_FORMATS


@pytest.mark.parametrize(
    "extension",
    [".png", ".jpg", ".jpeg"]
)
def test_process_image(
    tmp_path,
    monkeypatch,
    extension
):

    path = tmp_path / f"sample{extension}"

    Image.new(
        "RGB",
        (200, 100),
        "white"
    ).save(path)

    monkeypatch.setattr(
        OCRService,
        "extract_text",
        lambda self, image: "Minimum CGPA is 8.0"
    )

    result = process_document(path)

    assert result["format"] == extension

    assert result["pages"][0]["method"] == "ocr"

    assert result["pages"][0]["page"] == 1

    assert "8.0" in result["text"]


def test_process_native_pdf(tmp_path):

    path = tmp_path / "native.pdf"

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Native document text"
        )

        document.save(path)

    result = process_document(path)

    assert result["pages"][0]["method"] == "native"

    assert "Native document text" in result["text"]


def test_process_scanned_pdf(
    tmp_path,
    monkeypatch
):

    image_path = tmp_path / "scan.png"

    pdf_path = tmp_path / "scan.pdf"

    Image.new(
        "RGB",
        (300, 150),
        "white"
    ).save(image_path)

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_image(
            page.rect,
            filename=str(image_path)
        )

        document.save(pdf_path)

    monkeypatch.setattr(
        OCRService,
        "extract_text",
        lambda self, image: "Scanned placement policy"
    )

    result = process_document(pdf_path)

    assert result["pages"][0]["method"] == "ocr"

    assert result["pages"][0]["page"] == 1

    assert result["text"] == "Scanned placement policy"
