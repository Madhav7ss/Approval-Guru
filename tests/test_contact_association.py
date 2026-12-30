from app.services.contact_association_service import CafIdentity, associate
from app.services.contact_extraction_service import extract_contacts, find_in_text
from app.services.pdf_extraction_service import PageText, parse_table

CAF = CafIdentity("Mr. Thirumurugan Ramalingam", "Director", "sim@acmewires.in", "xxxxxx6498",
                  "acme wires (india) private limited", "sim@acmewires.in", "xxxxxx6498")


def links(text):
    return [associate(c, CAF) for c in find_in_text(text, 1, "text")]


def test_applicant_named_is_high():
    [link] = links("Contact Person: Mr. Thirumurugan Ramalingam\nMobile: 9812345670")
    assert (link.category, link.level) == ("Applicant Contact", "High")
    assert "Thirumurugan" in link.evidence


def test_role_after_applicant_is_not_the_applicant():
    first, second = links("Contact Person: Mr. Thirumurugan Ramalingam\nMobile: 9812345670\n"
                          "Site Engineer: 9812345671")
    assert first.category == "Applicant Contact"
    assert (second.category, second.level, second.person) == ("Project Contact", "High", None)


def test_bare_number_is_unknown():
    [link] = links("Quantity and remarks\n9812345672")
    assert (link.category, link.level, link.person) == ("Unknown Association", "Low", None)


def test_other_person_wins_when_nearer():
    [link] = links("Submitted to Mr. Thirumurugan Ramalingam\nContact Person: Ms. Priya Kumar\n9812345673")
    assert (link.category, link.person) == ("Other Named Person", "Priya Kumar")


def test_paragraph_break_blocks_association():
    [link] = links("Mr. Thirumurugan Ramalingam\n\n\nHelpline\n9812345674")
    assert link.category == "Unknown Association"


def test_masked_digits_alone_are_only_medium():
    [link] = links("Call 9812346498")
    assert (link.category, link.level, link.verification) == (
        "Applicant Contact", "Medium", "partial_caf_match")


def test_consultant():
    [link] = links("EIA Consultant: Dr. S. Kumar, Green Labs\n9812345675")
    assert link.category == "Environmental Consultant Contact"


def test_emails():
    assert links("sim@acmewires.in")[0].level == "High"
    assert links("info@acmewires.in")[0].category == "Company Contact"
    assert links("info@other.org")[0].category == "Unknown Association"


def test_named_table_row():
    _, named = parse_table([["Sl", "NAME", "DESIGNATION", "MOBILE"],
                            ["1", "K.R.THIRUMURUGAN", "Head", "98123 45676"]])
    [contact] = extract_contacts([PageText(1, "98123 45676", "text", "", named)])
    link = associate(contact, CAF)
    assert (link.category, link.person, link.level) == ("Other Named Person", "K.R.THIRUMURUGAN", "High")
    assert "does not confirm" in link.description
