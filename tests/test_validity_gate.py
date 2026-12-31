from pathlib import Path

import pymupdf
import pytest

from app.core.config import Settings
from app.schemas.llm_extraction import SealVerificationResult
from app.services.contact_validation_service import ValidatedContact
from app.services.page_triage_service import triage_pdf
from app.services.seal_verification_service import (DocumentSealVerificationOutput, PageSealRecord,
                                                    SubSectionSealLookup)
from app.services.validity_gate_service import evaluate_contact_validity, evaluate_document_contacts


def _contact(**overrides) -> ValidatedContact:
    base = {
        "document_id": 29,
        "page_number": 1,
        "extraction_method": "llm_text",
        "document_sub_section": "sec-1",
        "source_model": "gpt-6-luna",
        "raw_value": "9962730900",
        "normalised_value": "+919962730900",
        "contact_type": "mobile",
        "associated_person": "Dr. N. Kamaraj",
        "designation": "Director (P&D)",
        "associated_organisation": "Valliammai Society",
        "relation_to_proposal": "caf_applicant",
        "original_relation_to_proposal": "caf_applicant",
        "matched_identity_name": "Dr. N. Kamaraj, Ph.D",
        "name_match_score": 0.95,
        "org_match_score": 1.0,
        "co_applicant_confirmed": False,
        "evidence_quote": "Dr. N. Kamaraj Mobile: 9962730900",
        "evidence_verified": True,
        "confidence": 0.95,
        "is_visually_ambiguous": False,
        "reasoning": "Printed beside applicant name.",
        "initial_reading_value": None,
        "high_dpi_reading_value": None,
        "readings_agree": None,
        "needs_review": False,
        "review_reasons": (),
        "validation_notes": (),
    }
    base.update(overrides)
    return ValidatedContact(**base)


def _seal_record(
    *,
    page_number: int = 2,
    sub_section_id: str = "sec-1",
    has_company_seal: bool = False,
    has_government_seal: bool = False,
    has_handwritten_signature: bool = False,
    has_digital_signature: bool = False,
    confidence: float = 0.92,
) -> PageSealRecord:
    return PageSealRecord(
        page_number=page_number,
        sub_section_id=sub_section_id,
        result=SealVerificationResult(
            page_number=page_number,
            document_sub_section=sub_section_id,
            has_company_seal=has_company_seal,
            has_government_seal=has_government_seal,
            has_handwritten_signature=has_handwritten_signature,
            has_digital_signature=has_digital_signature,
            seal_text="Valliammai Society" if has_company_seal else ("SEIAA" if has_government_seal else None),
            seal_matches_company=has_company_seal,
            confidence=confidence,
            visual_evidence="Inspected at 200 DPI.",
        ),
        org_match_verified=has_company_seal,
        matched_organisation="Valliammai Society" if has_company_seal else None,
        has_any_seal=has_company_seal or has_government_seal,
        has_any_signature=has_handwritten_signature or has_digital_signature,
        has_pdf_sig_field_hint=False,
        source_model="gpt-6-luna",
    )


def _lookup(scope_status: str, record: PageSealRecord | None = None, *, notes=(), sub_id="sec-1",
            hint: bool = False) -> SubSectionSealLookup:
    return SubSectionSealLookup(
        sub_section_id=sub_id,
        scope_status=scope_status,
        seal_record=record,
        has_pdf_sig_field_hint=hint,
        notes=tuple(notes),
    )


@pytest.mark.parametrize(
    "relation",
    ["caf_applicant", "director_or_signatory", "company_general", "project_staff"],
)
def test_relevant_contact_with_company_seal_is_valid_without_signature(relation):
    decision = evaluate_contact_validity(
        contact=_contact(relation_to_proposal=relation, original_relation_to_proposal=relation),
        seal_lookup=_lookup("sealed", _seal_record(has_company_seal=True, has_handwritten_signature=False)),
        seal_required_for_valid=True,
        require_signature_with_seal=False,
    )
    assert decision.validity_status == "valid"
    assert decision.is_document_sealed is True
    assert decision.has_company_seal is True
    assert decision.seal_page_number == 2


def test_government_seal_satisfies_seal_requirement():
    decision = evaluate_contact_validity(
        contact=_contact(),
        seal_lookup=_lookup("sealed", _seal_record(has_government_seal=True)),
        seal_required_for_valid=True,
        require_signature_with_seal=False,
    )
    assert decision.validity_status == "valid"
    assert decision.has_government_seal is True


def test_require_signature_with_seal_enforced_when_true():
    decision = evaluate_contact_validity(
        contact=_contact(),
        seal_lookup=_lookup("sealed", _seal_record(has_company_seal=True, has_handwritten_signature=False)),
        seal_required_for_valid=True,
        require_signature_with_seal=True,
    )
    assert decision.validity_status == "needs_review"
    assert "signature_required_with_seal_missing" in decision.reasons

    decision_with_sig = evaluate_contact_validity(
        contact=_contact(),
        seal_lookup=_lookup("sealed", _seal_record(has_company_seal=True, has_handwritten_signature=True)),
        seal_required_for_valid=True,
        require_signature_with_seal=True,
    )
    assert decision_with_sig.validity_status == "valid"


def test_signed_letter_without_circular_seal_remains_needs_review():
    signed = _lookup("signed_only", _seal_record(has_handwritten_signature=True))
    # Default: SEAL_REQUIRED_FOR_VALID=true
    d1 = evaluate_contact_validity(contact=_contact(), seal_lookup=signed, seal_required_for_valid=True)
    assert d1.validity_status == "needs_review"
    assert "signed_without_circular_or_govt_seal" in d1.reasons

    # Preserved even when SEAL_REQUIRED_FOR_VALID=false unless explicitly approved
    d2 = evaluate_contact_validity(contact=_contact(), seal_lookup=signed, seal_required_for_valid=False)
    assert d2.validity_status == "needs_review"
    assert "signed_without_circular_or_govt_seal" in d2.reasons

    # Explicit review override permits valid when seal is not required
    d3 = evaluate_contact_validity(
        contact=_contact(),
        seal_lookup=signed,
        seal_required_for_valid=False,
        explicit_review_approved_signed_only=True,
    )
    assert d3.validity_status == "valid"


def test_seal_optional_false_keeps_identity_evidence_and_relation_mandatory():
    no_seal = _lookup("no_seal", None)
    # Clean relevant verified contact becomes valid when seal is optional.
    assert evaluate_contact_validity(
        contact=_contact(), seal_lookup=no_seal, seal_required_for_valid=False
    ).validity_status == "valid"

    # When seal IS required, becomes unverified_no_seal.
    d_req = evaluate_contact_validity(
        contact=_contact(), seal_lookup=no_seal, seal_required_for_valid=True
    )
    assert d_req.validity_status == "unverified_no_seal"
    assert "no_seal_detected" in d_req.reasons

    # Missing evidence STILL blocks valid even when SEAL_REQUIRED_FOR_VALID=false.
    d_ev = evaluate_contact_validity(
        contact=_contact(evidence_verified=False), seal_lookup=no_seal, seal_required_for_valid=False
    )
    assert d_ev.validity_status == "needs_review"
    assert "contact_evidence_not_verified" in d_ev.reasons

    # Borderline confidence STILL blocks valid even when SEAL_REQUIRED_FOR_VALID=false.
    d_conf = evaluate_contact_validity(
        contact=_contact(confidence=0.60), seal_lookup=no_seal, seal_required_for_valid=False
    )
    assert d_conf.validity_status == "needs_review"
    assert "borderline_contact_confidence" in d_conf.reasons


def test_co_applicant_eligible_only_when_explicitly_confirmed():
    sealed = _lookup("sealed", _seal_record(has_company_seal=True))
    confirmed = evaluate_contact_validity(
        contact=_contact(
            relation_to_proposal="co_applicant_entity",
            original_relation_to_proposal="co_applicant_entity",
            associated_organisation="M/s. SRM IST",
            co_applicant_confirmed=True,
        ),
        seal_lookup=sealed,
    )
    assert confirmed.validity_status == "valid"

    unconfirmed = evaluate_contact_validity(
        contact=_contact(
            relation_to_proposal="co_applicant_entity",
            original_relation_to_proposal="co_applicant_entity",
            associated_organisation="Unknown Partner",
            co_applicant_confirmed=False,
        ),
        seal_lookup=sealed,
    )
    assert unconfirmed.validity_status == "needs_review"
    assert "co_applicant_not_confirmed_in_profile" in unconfirmed.reasons


def test_conflicting_readings_and_borderline_seal_force_needs_review():
    sealed = _lookup("sealed", _seal_record(has_company_seal=True, confidence=0.95))
    d_conflict = evaluate_contact_validity(
        contact=_contact(
            initial_reading_value="9862730900",
            high_dpi_reading_value="9962730900",
            readings_agree=False,
            needs_review=True,
            review_reasons=("initial_and_300dpi_readings_disagree",),
        ),
        seal_lookup=sealed,
    )
    assert d_conflict.validity_status == "needs_review"
    assert "conflicting_mobile_readings" in d_conflict.reasons

    low_seal = _lookup("sealed", _seal_record(has_company_seal=True, confidence=0.55))
    d_seal = evaluate_contact_validity(contact=_contact(), seal_lookup=low_seal)
    assert d_seal.validity_status == "needs_review"
    assert "borderline_seal_confidence" in d_seal.reasons


@pytest.mark.parametrize("relation", ["consultant", "government_officer", "third_party", "unknown"])
def test_irrelevant_and_unsupported_relations(relation):
    sealed = _lookup("sealed", _seal_record(has_company_seal=True))
    decision = evaluate_contact_validity(
        contact=_contact(relation_to_proposal=relation),
        seal_lookup=sealed,
    )
    assert decision.validity_status == "irrelevant"


def test_evaluate_document_contacts_respects_subsection_isolation(tmp_path: Path):
    pdf = tmp_path / "bundle.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text(
        (72, 72),
        "Ref: L1/01\nDate: 01/01/2026\nTo\nThe Officer\nSub: Unsigned Letter\n"
        "Mobile: 9812345670\nYours faithfully\nFor Sender",
    )
    doc.new_page().insert_text(
        (72, 72),
        "Ref: L2/02\nDate: 02/01/2026\nTo\nThe Chairman\nSub: Sealed Letter\n"
        "Mobile: 9962730900\nYours faithfully\nFor Valliammai Society\nAuthorized Signatory",
    )
    doc.save(pdf)
    doc.close()

    triage = triage_pdf(pdf, document_name="Bundle")
    seal_sec1 = _seal_record(page_number=1, sub_section_id="sec-1")
    seal_sec2 = _seal_record(page_number=2, sub_section_id="sec-2", has_company_seal=True)
    seal_output = DocumentSealVerificationOutput(
        proposal_id=2,
        document_id=11,
        has_pdf_sig_field_hint=False,
        page_results={1: seal_sec1, 2: seal_sec2},
        sub_section_results={"sec-1": [seal_sec1], "sec-2": [seal_sec2]},
        completed_pages=[1, 2],
        summary_record=seal_sec2,
    )
    contacts = [
        _contact(page_number=1, document_sub_section="sec-1", normalised_value="+919812345670"),
        _contact(page_number=2, document_sub_section="sec-2", normalised_value="+919962730900"),
    ]
    settings = Settings(
        extraction_mode="llm",
        max_llm_cost_per_proposal_usd=1.00,
        seal_required_for_valid=True,
        require_signature_with_seal=False,
    )
    gated = evaluate_document_contacts(
        contacts=contacts, triage=triage, seal_output=seal_output, settings=settings
    )
    assert [g.decision.validity_status for g in gated] == ["unverified_no_seal", "valid"]
    assert gated[0].decision.is_document_sealed is False
    assert gated[1].decision.is_document_sealed is True
