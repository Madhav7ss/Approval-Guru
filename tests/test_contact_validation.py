from app.schemas.llm_extraction import IdentityPerson, ProposalIdentityProfile
from app.services.contact_validation_service import (fuzzy_name_match_score, fuzzy_org_match_score,
                                                     validate_document_contacts)
from app.services.llm_contact_service import ExtractedContactRecord


def _profile() -> ProposalIdentityProfile:
    return ProposalIdentityProfile(
        proposal_number="SIA/TN/INFRA2/599498/2026",
        single_window_number="SW/301579/2026",
        company_names=["Valliammai Society"],
        co_applicant_entities=["M/s. SRM IST"],
        parent_organisations=[],
        key_people=[
            IdentityPerson(
                name="Dr. N. Kamaraj, Ph.D",
                designation="Director (P&D)",
                role_type="applicant",
                source_section="CAF",
                evidence_quote="Dr. N. Kamaraj, Ph.D",
            ),
            IdentityPerson(
                name="Mr. Thirukumaran",
                designation="Trustee",
                role_type="director",
                source_section="CAF",
                evidence_quote="Mr. Thirukumaran",
            ),
        ],
        known_emails=["office@valliammai.edu.in"],
    )


def _record(**overrides) -> ExtractedContactRecord:
    base = {
        "page_number": 1,
        "extraction_method": "llm_text",
        "document_sub_section": "sec-1",
        "raw_value": "+91 99627 30900",
        "normalised_value": "+919962730900",
        "contact_type": "mobile",
        "associated_person": "Dr. N. Kamaraj",
        "designation": "Director (P&D)",
        "associated_organisation": "Valliammai Society",
        "relation_to_proposal": "caf_applicant",
        "matched_identity_name": "Dr. N. Kamaraj",
        "evidence_quote": "Dr. N. Kamaraj Mobile: +91 99627 30900",
        "confidence": 0.95,
        "is_visually_ambiguous": False,
        "reasoning": "Printed next to applicant name.",
        "source_model": "gpt-6-luna",
    }
    base.update(overrides)
    return ExtractedContactRecord(**base)


def test_mobile_and_email_normalisation_and_dummy_rejection():
    page_text = (
        "Dr. N. Kamaraj Mobile: 099627-30900 Dummy: 1234567890 Repeated: 9999999999 "
        "Mail: OFFICE@VALLIAMMAI.EDU.IN Bad: logo.png"
    )
    records = [
        _record(raw_value="099627-30900", evidence_quote="Mobile: 099627-30900"),
        _record(raw_value="1234567890", normalised_value="+911234567890", evidence_quote="Dummy: 1234567890"),
        _record(raw_value="9999999999", normalised_value="+919999999999", evidence_quote="Repeated: 9999999999"),
        _record(
            raw_value="OFFICE@VALLIAMMAI.EDU.IN",
            normalised_value="office@valliammai.edu.in",
            contact_type="email",
            relation_to_proposal="company_general",
            evidence_quote="Mail: OFFICE@VALLIAMMAI.EDU.IN",
        ),
        _record(
            raw_value="logo.png",
            normalised_value="logo.png",
            contact_type="email",
            evidence_quote="Bad: logo.png",
        ),
    ]
    res = validate_document_contacts(
        records, identity_profile=_profile(), document_id=29, page_texts={1: page_text}
    )
    assert [(c.contact_type, c.normalised_value) for c in res.accepted] == [
        ("mobile", "+919962730900"),
        ("email", "office@valliammai.edu.in"),
    ]
    reasons = [r.reason for r in res.rejected]
    assert reasons.count("invalid_or_dummy_mobile") == 2
    assert reasons.count("invalid_email_format") == 1


def test_digital_evidence_verification_rejects_hallucination_and_non_phone_label():
    page_text = "GSTIN: 9812345670\nDr. N. Kamaraj project note."
    records = [
        _record(raw_value="9812345670", normalised_value="+919812345670"),  # GSTIN label
        _record(raw_value="9876543211", normalised_value="+919876543211"),  # not in text
    ]
    res = validate_document_contacts(
        records, identity_profile=_profile(), document_id=10, page_texts={1: page_text}
    )
    assert res.accepted == []
    assert [r.reason for r in res.rejected] == [
        "non_phone_label_context",
        "mobile_digits_not_found_in_page_text",
    ]


def test_scanned_evidence_and_conflicting_high_dpi_readings_preserved():
    records = [
        # Missing visual evidence
        _record(
            extraction_method="llm_vision",
            evidence_quote="",
            initial_reading_value="+91 99627 30900",
        ),
        # Disagreeing initial vs 300-DPI reading -> preserved, needs_review
        _record(
            extraction_method="llm_vision",
            raw_value="9862730900",
            normalised_value="+919862730900",
            evidence_quote="N KAMRAJ Mobile No. 9862730900",
            initial_reading_value="9862730900",
            high_dpi_reading_value="9962730900",
            readings_agree=False,
            needs_review=True,
            review_reason="initial_and_300dpi_readings_disagree",
        ),
        # Digit mismatch between normalised value and quote
        _record(
            extraction_method="llm_vision",
            raw_value="9811122233",
            normalised_value="+919811122233",
            evidence_quote="Mobile No. 9811122244",
            initial_reading_value="9811122233",
        ),
    ]
    res = validate_document_contacts(records, identity_profile=_profile(), document_id=29)
    assert len(res.accepted) == 3

    missing_ev, conflict, mismatch = res.accepted
    assert missing_ev.evidence_verified is False
    assert missing_ev.needs_review is True
    assert "missing_visual_evidence" in missing_ev.review_reasons

    assert conflict.initial_reading_value == "9862730900"
    assert conflict.high_dpi_reading_value == "9962730900"
    assert conflict.readings_agree is False
    assert conflict.needs_review is True
    assert "initial_and_300dpi_readings_disagree" in conflict.review_reasons

    assert mismatch.evidence_verified is False
    assert mismatch.needs_review is True
    assert "evidence_digits_mismatch" in mismatch.review_reasons


def test_fuzzy_name_and_organisation_matching():
    assert fuzzy_name_match_score("N KAMRAJ", "Dr. N. Kamaraj, Ph.D") >= 0.80
    assert fuzzy_name_match_score("Kamaraj N", "Dr. N. Kamaraj, Ph.D") >= 0.80
    assert fuzzy_name_match_score("Priya Kumar", "Dr. N. Kamaraj, Ph.D") < 0.60

    assert fuzzy_org_match_score("Valliammai Society", "M/s. Valliammai Society") >= 0.90
    assert fuzzy_org_match_score("SRM IST", "M/s. SRM IST") >= 0.90
    assert fuzzy_org_match_score("Green Labs Pvt Ltd", "Valliammai Society") < 0.50


def test_unsupported_relationship_claims_downgraded_and_co_applicant_confirmed():
    page_text = (
        "Unknown Person: 9812345670\n"
        "Random Co: 9812345671\n"
        "M/s. SRM IST: 9812345672\n"
        "Not Listed Trust: 9812345673\n"
        "N KAMRAJ: 9962730900"
    )
    records = [
        _record(
            raw_value="9812345670",
            associated_person="Unknown Person",
            associated_organisation="Unrelated Corp",
            matched_identity_name=None,
            relation_to_proposal="caf_applicant",
        ),
        _record(
            raw_value="9812345671",
            associated_person=None,
            associated_organisation="Random Co",
            matched_identity_name=None,
            relation_to_proposal="company_general",
        ),
        _record(
            raw_value="9812345672",
            associated_person=None,
            associated_organisation="SRM IST",
            matched_identity_name="M/s. SRM IST",
            relation_to_proposal="co_applicant_entity",
        ),
        _record(
            raw_value="9812345673",
            associated_person=None,
            associated_organisation="Not Listed Trust",
            matched_identity_name="Not Listed Trust",
            relation_to_proposal="co_applicant_entity",
        ),
        _record(
            raw_value="9962730900",
            associated_person="N KAMRAJ",
            matched_identity_name="N KAMRAJ",
            relation_to_proposal="caf_applicant",
        ),
    ]
    res = validate_document_contacts(
        records, identity_profile=_profile(), document_id=29, page_texts={1: page_text}
    )
    by_num = {c.normalised_value: c for c in res.accepted}

    assert by_num["+919812345670"].relation_to_proposal == "unknown"
    assert by_num["+919812345670"].needs_review is True
    assert "unsupported_caf_applicant_claim" in by_num["+919812345670"].review_reasons

    assert by_num["+919812345671"].relation_to_proposal == "unknown"
    assert "unsupported_company_claim" in by_num["+919812345671"].review_reasons

    assert by_num["+919812345672"].relation_to_proposal == "co_applicant_entity"
    assert by_num["+919812345672"].co_applicant_confirmed is True
    assert by_num["+919812345672"].needs_review is False

    assert by_num["+919812345673"].relation_to_proposal == "unknown"
    assert by_num["+919812345673"].co_applicant_confirmed is False
    assert "unconfirmed_co_applicant_entity" in by_num["+919812345673"].review_reasons

    # Fuzzy match: N KAMRAJ -> Dr. N. Kamaraj, Ph.D
    assert by_num["+919962730900"].relation_to_proposal == "caf_applicant"
    assert by_num["+919962730900"].matched_identity_name == "Dr. N. Kamaraj, Ph.D"
    assert by_num["+919962730900"].name_match_score >= 0.80


def test_deduplication_per_document_value_page():
    page_text = "Dr. N. Kamaraj Mobile: 9962730900"
    records = [
        _record(page_number=1, raw_value="9962730900", confidence=0.80),
        _record(page_number=1, raw_value="+91 99627 30900", confidence=0.96),
        _record(page_number=2, raw_value="9962730900", confidence=0.90),
    ]
    res = validate_document_contacts(
        records, identity_profile=_profile(), document_id=5,
        page_texts={1: page_text, 2: page_text},
    )
    assert [(c.document_id, c.normalised_value, c.page_number, c.confidence) for c in res.accepted] == [
        (5, "+919962730900", 1, 0.96),
        (5, "+919962730900", 2, 0.90),
    ]
    assert [r.reason for r in res.rejected] == ["duplicate"]


def test_legitimate_pdf_contact_accepted_even_when_completely_different_from_caf_mobile():
    # Suppose CAF displayed default mobile xxxxxx1234 — completely different from 9962730900.
    # Validation takes ONLY ProposalIdentityProfile (no mobile field at all) and accepts 9962730900.
    page_text = "Signed by Dr. N. Kamaraj, Director (P&D). Mobile: 9962730900"
    res = validate_document_contacts(
        [_record(raw_value="9962730900")],
        identity_profile=_profile(),
        document_id=29,
        page_texts={1: page_text},
    )
    assert len(res.accepted) == 1
    assert res.accepted[0].normalised_value == "+919962730900"
    assert res.accepted[0].relation_to_proposal == "caf_applicant"
    assert res.accepted[0].evidence_verified is True
    assert res.accepted[0].needs_review is False
