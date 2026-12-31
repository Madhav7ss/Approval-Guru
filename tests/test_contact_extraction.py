import pytest

from app.services.contact_extraction_service import extract_contacts, find_in_text
from app.services.pdf_extraction_service import PageText
from app.utils.validators import normalise_email, normalise_mobile


@pytest.mark.parametrize("raw", ["9812345670", "+91 9812345670", "+91-9812345670", "09812345670",
                                 "98123 45670", "91-9812345670", "981-234-5670"])
def test_mobile_formats(raw):
    found = find_in_text(f"Mobile: {raw}.", 1, "text")
    assert [c.normalised for c in found] == ["+919812345670"]


@pytest.mark.parametrize("text", [
    "Landline 914447424952", "A/c No: 9812345670", "GSTIN 33AABCL9812345670",
    "Cost 9812345670.50", "Ref 2026/9812345670", "10 9812 345 67 0", "1234567890",
    "HS code 9812345670", "Solar Power 898 500 1398"])
def test_not_a_mobile(text):
    assert find_in_text(text, 1, "text") == []


def test_emails_and_page_deduplication():
    pages = [PageText(1, "Mail: Project.Manager@Example.in. also project.manager@example.in", "text"),
             PageText(2, "project.manager@example.in", "text")]
    assert [(c.normalised, c.page_number) for c in extract_contacts(pages)] == [
        ("project.manager@example.in", 1), ("project.manager@example.in", 2)]


def test_dummy_and_invalid_normalisation():
    assert normalise_mobile("9999999999") is None
    assert normalise_mobile("1234567890") is None
    assert normalise_email("logo.png") is None
    assert normalise_email("bad..mail@example.com") is None
