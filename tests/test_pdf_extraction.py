import pymupdf

from app.services.contact_extraction_service import extract_contacts
from app.services.pdf_extraction_service import extract_pdf


def test_all_pages_are_read(tmp_path):
    path = tmp_path / "a.pdf"
    doc = pymupdf.open()
    for number in ("9812345670", "9812345671"):
        doc.new_page().insert_text((72, 72), f"Contact Person: Mr. Ravi Kumar, mobile number {number} "
                                             "for any queries about this project.")
    doc.save(path)
    result = extract_pdf(path)
    assert result.page_count == 2
    assert sorted((c.normalised, c.page_number) for c in extract_contacts(result.pages)) == [
        ("+919812345670", 1), ("+919812345671", 2)]
