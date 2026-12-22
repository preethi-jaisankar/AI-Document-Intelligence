from PIL import Image

from backend.services.ocr_service import OCRService

from backend.services.scanned_pdf_processor import (
    ScannedPDFProcessor
)


def test_image_preprocessing():

    service = OCRService()

    image = Image.new(
        "RGB",
        (200, 100),
        "white"
    )

    result = service.preprocess_image(image)

    assert result.mode == "L"

    assert result.size == (200, 100)


def test_ocr_text_extraction(monkeypatch):

    service = OCRService()

    monkeypatch.setattr(
        service,
        "configure_tesseract",
        lambda: None
    )

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        lambda *args, **kwargs: "Minimum CGPA is 8.0"
    )

    image = Image.new(
        "RGB",
        (200, 100),
        "white"
    )

    result = service.extract_text(image)

    assert result == "Minimum CGPA is 8.0"


def test_native_pdf_page():

    class FakePage:

        def get_text(self):

            return "Native PDF text"

    processor = ScannedPDFProcessor()

    result = processor.extract_page(FakePage())

    assert result["method"] == "native"

    assert result["text"] == "Native PDF text"


def test_scanned_pdf_page(monkeypatch):

    class FakePixmap:

        width = 10

        height = 10

        samples = bytes(10 * 10 * 3)

    class FakePage:

        def get_text(self):

            return ""

        def get_pixmap(self, **kwargs):

            return FakePixmap()

    processor = ScannedPDFProcessor()

    monkeypatch.setattr(
        processor.ocr_service,
        "extract_text",
        lambda image: "Scanned document text"
    )

    result = processor.extract_page(FakePage())

    assert result["method"] == "ocr"

    assert result["text"] == "Scanned document text"


def test_image_file_extraction(tmp_path, monkeypatch):

    image_path = tmp_path / "test.png"

    Image.new(
        "RGB",
        (100, 100),
        "white"
    ).save(image_path)

    service = OCRService()

    monkeypatch.setattr(
        service,
        "extract_text",
        lambda image: "Image document text"
    )

    assert service.extract_image_file(
        image_path
    ) == "Image document text"
