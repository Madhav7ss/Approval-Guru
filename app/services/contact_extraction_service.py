from dataclasses import dataclass

from app.services.pdf_extraction_service import PageText
from app.utils.validators import (EMAIL_RE, MOBILE_RE, NOT_A_PHONE_RE, is_table_figures,
                                  normalise_email, normalise_mobile)


@dataclass
class FoundContact:
    value: str
    normalised: str
    contact_type: str  # mobile | email
    page_number: int
    start: int
    end: int
    method: str
    source_text: str  # the full text (page or table rows) the offsets refer to
    surrounding: str
    row_name: str | None = None  # set when a table has a NAME column
    row_designation: str | None = None


def find_in_text(text: str, page_number: int, method: str) -> list[FoundContact]:
    matches = []
    for m in EMAIL_RE.finditer(text):
        normalised = normalise_email(m.group())
        if normalised:
            matches.append((m, "email", normalised))
    for m in MOBILE_RE.finditer(text):
        if NOT_A_PHONE_RE.search(text[max(0, m.start() - 30):m.start()]):
            continue
        if is_table_figures(m.group(), text[max(0, m.start() - 40):m.start()]):
            continue
        normalised = normalise_mobile(m.group())
        if normalised:
            matches.append((m, "mobile", normalised))
    return [FoundContact(m.group().strip(), normalised, kind, page_number, m.start(), m.end(),
                         method, text, text[max(0, m.start() - 200):m.end() + 100].strip())
            for m, kind, normalised in matches]


def extract_contacts(pages: list[PageText]) -> list[FoundContact]:
    """Every contact on every page; one entry per (value, page). Named table rows win."""
    found: dict[tuple[str, int], FoundContact] = {}
    for page in pages:
        candidates = []
        for row in page.named_rows:
            for contact in find_in_text(row.text, page.number, "table"):
                contact.row_name, contact.row_designation = row.name, row.designation
                candidates.append(contact)
        candidates += find_in_text(page.text, page.number, page.method)
        candidates += find_in_text(page.tables, page.number, "table")
        for contact in candidates:
            found.setdefault((contact.normalised, contact.page_number), contact)
    return list(found.values())
