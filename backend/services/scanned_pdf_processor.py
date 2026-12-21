import pymupdf

from PIL import Image

from backend.services.ocr_service import OCRService


class ScannedPDFProcessor:

    def __init__(self):

        self.ocr_service = OCRService()

    def extract_page(self, page):

        native_text = page.get_text().strip()

        if native_text:

            return {
                "text": native_text,
                "method": "native"
            }

        pixmap = page.get_pixmap(
            dpi=300,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples
        )

        extracted_text = self.ocr_service.extract_text(
            image
        )

        return {
            "text": extracted_text,
            "method": "ocr"
        }

    def extract_document(self, file_path):

        results = []

        with pymupdf.open(file_path) as document:

            for page_number, page in enumerate(
                document,
                start=1
            ):

                result = self.extract_page(page)

                results.append({
                    "page": page_number,
                    **result
                })

        return results
