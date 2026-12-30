"""Read the text in an image file (scans, photos, screenshots of documents)."""
import io
import sys
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

if __name__ == "__main__":  # lets the file run directly, not only with -m
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services.pdf_extraction_service import ocr_available


async def image_to_text(image: str | Path | bytes) -> str:
    """Return the text found in an image, given as a file path or raw bytes.

    Raises RuntimeError if Tesseract is not installed.
    """
    if not ocr_available():
        raise RuntimeError("Tesseract not found: install it or set TESSERACT_CMD")
    source = io.BytesIO(image) if isinstance(image, bytes) else image
    with Image.open(source) as opened:
        # Apply the camera's rotation flag so phone photos are read upright.
        upright = ImageOps.exif_transpose(opened)
        return pytesseract.image_to_string(upright).strip()


if __name__ == "__main__":
    IMAGE_PATH = r"C:\Users\madhavan.s\Downloads\download.png"  # put your image path here
    print(image_to_text(IMAGE_PATH))
