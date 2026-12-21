import os
import shutil

from pathlib import Path

import pytesseract

from PIL import Image, ImageOps


class OCRService:

    def configure_tesseract(self):

        configured_path = os.environ.get(
            "TESSERACT_CMD"
        )

        if configured_path:

            pytesseract.pytesseract.tesseract_cmd = (
                configured_path
            )

            return

        system_path = shutil.which("tesseract")

        if system_path:

            pytesseract.pytesseract.tesseract_cmd = (
                system_path
            )

            return

        windows_path = Path(
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        if windows_path.exists():

            pytesseract.pytesseract.tesseract_cmd = (
                str(windows_path)
            )

    def preprocess_image(self, image):

        image = ImageOps.exif_transpose(image)

        image = ImageOps.grayscale(image)

        image = ImageOps.autocontrast(image)

        return image

    def extract_text(self, image, language="eng"):

        self.configure_tesseract()

        processed_image = self.preprocess_image(image)

        try:

            text = pytesseract.image_to_string(
                processed_image,
                lang=language,
                timeout=60
            )

        except pytesseract.TesseractNotFoundError as error:

            raise RuntimeError(
                "Tesseract OCR is not installed or configured."
            ) from error

        return text.strip()

    def extract_image_file(self, file_path):

        with Image.open(file_path) as image:

            return self.extract_text(image)
