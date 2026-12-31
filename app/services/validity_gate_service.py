"""Stage 6: Deterministic Contact Validity Gate.

Combines Phase 6 validated contacts with Phase 7 sub-section-scoped seal verification
results and produces one final status per contact:
  - `valid`
  - `needs_review`
  - `unverified_no_seal`
  - `irrelevant`

Pure deterministic Python rule engine:
- ZERO LLM calls; an LLM can never override a validity decision.
- ZERO CAF mobile/landline comparisons.
- Respects Phase 7 sub-section isolation strictly.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings
from app.services.contact_validation_service import ValidatedContact
from app.services.page_triage_service import DocumentTriageResult
from app.services.seal_verification_service import (CRYPTO_DISCLAIMER,
                                                    DocumentSealVerificationOutput,
                                                    SubSectionSealLookup,
                                                    resolve_seal_for_contact)

ValidityStatus = Literal["valid", "needs_review", "unverified_no_seal", "irrelevant"]

RELEVANT_RELATIONS: frozenset[str] = frozenset({
    "caf_applicant",
    "director_or_signatory",
    "co_applicant_entity",
    "company_general",
    "project_staff",
})

DEFAULT_MIN_CONTACT_CONFIDENCE = 0.70
DEFAULT_MIN_SEAL_CONFIDENCE = 0.70


@dataclass(frozen=True)
class ValidityDecision:
    validity_status: ValidityStatus
    is_document_sealed: bool
    seal_page_number: int | None
    has_company_seal: bool
    has_government_seal: bool
    has_signature: bool
    has_pdf_sig_field_hint: bool
    sub_section_id: str | None
    reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    disclaimer: str = CRYPTO_DISCLAIMER


@dataclass(frozen=True)
class GatedContact:
    contact: ValidatedContact
    seal_lookup: SubSectionSealLookup
    decision: ValidityDecision


def _add_unique(target: list[str], items: Sequence[str] | str) -> None:
    if isinstance(items, str):
        if items and items not in target:
            target.append(items)
        return
    for item in items:
        if item and item not in target:
            target.append(item)


def evaluate_contact_validity(
    *,
    contact: ValidatedContact,
    seal_lookup: SubSectionSealLookup,
    seal_required_for_valid: bool = True,
    require_signature_with_seal: bool = False,
    min_contact_confidence: float = DEFAULT_MIN_CONTACT_CONFIDENCE,
    min_seal_confidence: float = DEFAULT_MIN_SEAL_CONFIDENCE,
    explicit_review_approved_signed_only: bool = False,
) -> ValidityDecision:
    """Apply deterministic validity rules to one validated contact + its scoped seal lookup."""
    record = seal_lookup.seal_record
    is_sealed = seal_lookup.scope_status == "sealed" and record is not None and record.has_any_seal
    has_company_seal = bool(record and record.result.has_company_seal)
    has_govt_seal = bool(record and record.result.has_government_seal)
    has_signature = bool(record and record.has_any_signature)
    seal_page = record.page_number if (is_sealed and record is not None) else None

    notes: list[str] = list(contact.validation_notes)
    if seal_lookup.has_pdf_sig_field_hint:
        _add_unique(notes, "pdf_sig_field_present_hint_only")

    # 1. Irrelevant or unsupported relationship -> irrelevant.
    if contact.relation_to_proposal not in RELEVANT_RELATIONS:
        reasons: list[str] = [f"relation:{contact.relation_to_proposal}"]
        _add_unique(reasons, contact.review_reasons)
        return ValidityDecision(
            validity_status="irrelevant",
            is_document_sealed=is_sealed,
            seal_page_number=seal_page,
            has_company_seal=has_company_seal,
            has_government_seal=has_govt_seal,
            has_signature=has_signature,
            has_pdf_sig_field_hint=seal_lookup.has_pdf_sig_field_hint,
            sub_section_id=seal_lookup.sub_section_id,
            reasons=tuple(reasons),
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    # 2. Collect mandatory contact/identity/reading review blockers (always enforced).
    review_reasons: list[str] = []
    if contact.readings_agree is False:
        _add_unique(review_reasons, "conflicting_mobile_readings")
    if not contact.evidence_verified:
        _add_unique(review_reasons, "contact_evidence_not_verified")
    if contact.relation_to_proposal == "co_applicant_entity" and not contact.co_applicant_confirmed:
        _add_unique(review_reasons, "co_applicant_not_confirmed_in_profile")
    if contact.confidence < min_contact_confidence:
        _add_unique(review_reasons, "borderline_contact_confidence")
    if contact.needs_review:
        _add_unique(review_reasons, contact.review_reasons or ("flagged_for_review",))

    # 3. Evaluate Phase 7 subsection-scoped seal policy.
    no_seal_only = False
    if seal_lookup.scope_status == "needs_review":
        _add_unique(review_reasons, seal_lookup.notes or ("uncertain_subsection_boundary",))
    elif seal_lookup.scope_status == "signed_only":
        # Preserved policy: signed company letter without circular/government seal stays
        # needs_review under BOTH SEAL_REQUIRED_FOR_VALID=true and false unless explicitly
        # approved by a separate review decision.
        if not explicit_review_approved_signed_only or seal_required_for_valid:
            _add_unique(review_reasons, "signed_without_circular_or_govt_seal")
        else:
            _add_unique(notes, "signed_only_explicitly_approved")
    elif seal_lookup.scope_status == "sealed":
        if record is None or record.result.confidence < min_seal_confidence:
            _add_unique(review_reasons, "borderline_seal_confidence")
        if require_signature_with_seal and not has_signature:
            _add_unique(review_reasons, "signature_required_with_seal_missing")
    elif seal_lookup.scope_status == "no_seal":
        if seal_required_for_valid:
            no_seal_only = True
        else:
            _add_unique(notes, "seal_optional_not_present")

    # 4. Final deterministic status assignment.
    if review_reasons:
        status: ValidityStatus = "needs_review"
        final_reasons = tuple(review_reasons)
    elif no_seal_only:
        status = "unverified_no_seal"
        final_reasons = ("no_seal_detected",)
    else:
        status = "valid"
        final_reasons = (
            ("sealed_and_verified",) if is_sealed else ("verified_without_seal_requirement",)
        )

    return ValidityDecision(
        validity_status=status,
        is_document_sealed=is_sealed,
        seal_page_number=seal_page,
        has_company_seal=has_company_seal,
        has_government_seal=has_govt_seal,
        has_signature=has_signature,
        has_pdf_sig_field_hint=seal_lookup.has_pdf_sig_field_hint,
        sub_section_id=seal_lookup.sub_section_id,
        reasons=final_reasons,
        notes=tuple(notes),
        disclaimer=CRYPTO_DISCLAIMER,
    )


def evaluate_document_contacts(
    *,
    contacts: Sequence[ValidatedContact],
    triage: DocumentTriageResult,
    seal_output: DocumentSealVerificationOutput,
    settings: Settings | None = None,
    seal_required_for_valid: bool | None = None,
    require_signature_with_seal: bool | None = None,
    min_contact_confidence: float = DEFAULT_MIN_CONTACT_CONFIDENCE,
    min_seal_confidence: float = DEFAULT_MIN_SEAL_CONFIDENCE,
) -> list[GatedContact]:
    """Gate all validated contacts in a document using Phase 7 subsection-scoped seals."""
    seal_req = (
        seal_required_for_valid
        if seal_required_for_valid is not None
        else (settings.seal_required_for_valid if settings is not None else True)
    )
    sig_req = (
        require_signature_with_seal
        if require_signature_with_seal is not None
        else (settings.require_signature_with_seal if settings is not None else False)
    )

    gated: list[GatedContact] = []
    for contact in contacts:
        lookup = resolve_seal_for_contact(
            contact_page=contact.page_number,
            contact_sub_section_id=contact.document_sub_section,
            triage=triage,
            seal_output=seal_output,
        )
        decision = evaluate_contact_validity(
            contact=contact,
            seal_lookup=lookup,
            seal_required_for_valid=seal_req,
            require_signature_with_seal=sig_req,
            min_contact_confidence=min_contact_confidence,
            min_seal_confidence=min_seal_confidence,
        )
        gated.append(GatedContact(contact=contact, seal_lookup=lookup, decision=decision))
    return gated
