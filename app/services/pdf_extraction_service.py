"""Page-by-page text extraction: PyMuPDF text and tables, Tesseract OCR for scans."""
import io
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from app.core.config import get_settings
from app.utils.validators import EMAIL_RE, MOBILE_RE

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 60
NAME_HEADER_RE = re.compile(r"(name( of (the )?(person|member|officer|official))?|contact person)", re.I)
CONTACT_HEADER_RE = re.compile(r"mobile|phone|contact (no|number)|e-?mail", re.I)


@dataclass
class NamedRow:
    """A table row under explicit NAME and MOBILE/E-MAIL column headers."""
    name: str
    designation: str | None
    text: str


@dataclass
class PageText:
    number: int
    text: str
    method: str  # text | ocr | table
    tables: str = ""
    named_rows: list[NamedRow] = field(default_factory=list)


@dataclass
class PdfText:
    pages: list[PageText] = field(default_factory=list)
    page_count: int = 0
    pages_needing_ocr: int = 0  # OCR wanted but unavailable or failed


def ocr_available() -> bool:
    cmd = get_settings().tesseract_cmd
    if not cmd:
        # winget installs either machine-wide or per user, and may not update PATH.
        defaults = [Path(os.environ.get(var, "")) / sub / "tesseract.exe" for var, sub in (
            ("ProgramFiles", "Tesseract-OCR"), ("LOCALAPPDATA", r"Programs\Tesseract-OCR"))]
        cmd = shutil.which("tesseract") or next((str(p) for p in defaults if p.is_file()), "")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return bool(cmd) and Path(cmd).exists()


def _needs_ocr(page: pymupdf.Page, text: str) -> bool:
    if len(text.strip()) < MIN_TEXT_CHARS:
        return bool(page.get_images()) or bool(page.get_drawings())
    # Mixed page: little text but a large image (e.g. a scanned letter with a typed header).
    area = abs(page.rect)
    images = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return len(text.strip()) < 600 and area > 0 and images / area > 0.4


def _ocr(page: pymupdf.Page) -> str:
    image = Image.open(io.BytesIO(page.get_pixmap(dpi=250).tobytes("png")))
    try:
        angle = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)["rotate"]
        if angle:
            image = image.rotate(-angle, expand=True)
    except pytesseract.TesseractError:
        pass  # too little text to detect orientation
    return pytesseract.image_to_string(image)


def parse_table(rows: list[list]) -> tuple[list[str], list[NamedRow]]:
    """Rows as 'cell | cell', plus the rows that sit under name + contact headers."""
    lines, named, header = [], [], None
    for row in rows:
        cells = [" ".join((c or "").split()) for c in row]
        if not any(cells):
            continue
        lines.append(" | ".join(c for c in cells if c))
        name_at = next((i for i, c in enumerate(cells) if NAME_HEADER_RE.fullmatch(c)), None)
        if name_at is not None and any(CONTACT_HEADER_RE.search(c) for c in cells):
            role_at = next((i for i, c in enumerate(cells) if c.lower() in ("designation", "role")), None)
            header = (name_at, role_at, len(cells))
            continue
        if header and len(cells) == header[2]:
            name = cells[header[0]]
            if re.fullmatch(r"[A-Za-z][A-Za-z .']{2,60}", name):
                role = cells[header[1]] if header[1] is not None else ""
                named.append(NamedRow(name, role or None, lines[-1]))
    return lines, named


def _tables(page: pymupdf.Page) -> tuple[str, list[NamedRow]]:
    lines, named = [], []
    for table in page.find_tables().tables:
        table_lines, table_named = parse_table(table.extract())
        lines += table_lines
        named += table_named
    return "\n".join(lines), named


def extract_pdf(path: Path) -> PdfText:
    result = PdfText()
    has_ocr = ocr_available()
    with pymupdf.open(path) as doc:
        result.page_count = doc.page_count
        for index, page in enumerate(doc):
            text, method = page.get_text("text", sort=True), "text"
            if _needs_ocr(page, text):
                if has_ocr:
                    try:
                        ocr_text = _ocr(page)
                        text, method = f"{text}\n{ocr_text}" if text.strip() else ocr_text, "ocr"
                    except Exception as exc:  # a bad page must not stop the document
                        log.warning("OCR failed on page %s: %s", index + 1, exc)
                        result.pages_needing_ocr += 1
                else:
                    result.pages_needing_ocr += 1
            tables, named_rows = "", []
            # Table finding is very slow, so only where a NAME + contact table is possible.
            if ((EMAIL_RE.search(text) or MOBILE_RE.search(text)) and CONTACT_HEADER_RE.search(text)
                    and re.search(r"\bname\b", text, re.I)):
                try:
                    tables, named_rows = _tables(page)
                except Exception as exc:
                    log.warning("Table extraction failed on page %s: %s", index + 1, exc)
            result.pages.append(PageText(index + 1, text, method, tables, named_rows))
    return result
