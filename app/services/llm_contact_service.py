"""Stage 3: LLM contact extraction for digital text and scanned/layered PDF pages.

All model calls go through the shared `OpenAIClient` (Responses API + Structured Outputs,
no hardcoded model names, no automatic fallback). CAF mobile/landline numbers and raw CAF
text are NEVER sent to the LLM or compared against extracted mobile numbers.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError
from app.schemas.llm_extraction import (ExtractedContactLLM, PageExtractionResult,
                                        ProposalIdentityProfile, RelationType)
from app.services.openai_client import ImageInput, OpenAIClient
from app.services.page_triage_service import DocumentTriageResult, render_page_png

HIGH_DPI_CONFIDENCE_THRESHOLD = 0.90
STANDARD_VISION_DPI = 180
HIGH_DPI_VERIFICATION_DPI = 300

TEXT_EXTRACTION_SYSTEM_PROMPT = """\
You extract mobile numbers and email addresses from one digital PARIVESH proposal PDF page.
Rules:
1. Extract ONLY contact values explicitly present in the provided page text. Never invent,
   guess, autocomplete, or hallucinate any mobile number or email address.
2. For each contact, return the verbatim raw_value, normalised_value (+91XXXXXXXXXX for Indian
   mobiles, lowercase for emails), contact_type, associated_person, designation,
   associated_organisation, relation_to_proposal, matched_identity_name, exact verbatim
   evidence_quote from the page, confidence (0.0-1.0), and brief reasoning.
3. Choose relation_to_proposal strictly from:
   caf_applicant, director_or_signatory, co_applicant_entity, company_general,
   project_staff, consultant, government_officer, third_party, unknown.
4. Match contacts using names, designations, organisations, and proposal relationships from
   the provided ProposalIdentityProfile JSON. If no person or company is linked, use unknown.
5. Set has_signature_block, has_seal_or_stamp, and needs_high_res_seal_check based on page cues.
6. If no contacts appear on the page, return an empty contacts list.
"""

VISION_EXTRACTION_SYSTEM_PROMPT = """\
You extract mobile numbers and email addresses visually from one scanned/layered PARIVESH PDF page.
Rules:
1. Read ONLY contact values visibly printed or written on the image. Never invent, guess,
   autocomplete, or hallucinate any digit or character.
2. Inspect tables carefully (keep multi-column Sender/Receiver or Name/Mobile rows aligned).
3. For each contact, return raw_value, normalised_value (+91XXXXXXXXXX for Indian mobiles,
   lowercase for emails), contact_type, associated_person, designation,
   associated_organisation, relation_to_proposal, matched_identity_name, exact verbatim
   evidence_quote, confidence (0.0-1.0), is_visually_ambiguous, and brief reasoning.
4. Set is_visually_ambiguous=true whenever any digit is smudged, broken, tiny, low-contrast,
   inside a dense receipt/stamp box, or visually uncertain (e.g., 8 vs 9, 3 vs 8, 0 vs 6).
5. Choose relation_to_proposal strictly from:
   caf_applicant, director_or_signatory, co_applicant_entity, company_general,
   project_staff, consultant, government_officer, third_party, unknown.
6. Set has_signature_block, has_seal_or_stamp, and needs_high_res_seal_check based on what is
   visually present on the page.
7. If no contacts appear on the image, return an empty contacts list.
"""

DIGIT_VERIFY_SYSTEM_PROMPT = """\
You are performing a focused 300-DPI digit verification of a single mobile number on a scanned
PARIVESH PDF page.
Rules:
1. Read ONLY the visible digits carefully. Never guess or fill in unclear digits.
2. Compare against the approximate context hint only to locate the right field on the page —
   report the exact digits actually visible in the 300-DPI image.
3. Set is_visually_ambiguous=true if any single digit remains uncertain (e.g., 8 vs 9, 3 vs 8).
4. Return raw_value, normalised_value, confidence (0.0-1.0), is_visually_ambiguous,
   verbatim evidence_quote, and brief reasoning.
"""


class DigitVerificationResult(BaseModel):
    """Focused 300-DPI verification reading for an uncertain scanned mobile number."""

    raw_value: str
    normalised_value: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_visually_ambiguous: bool = False
    evidence_quote: str
    reasoning: str


@dataclass(frozen=True)
class ExtractedContactRecord:
    """Phase 5 extraction output (prior to Phase 6 validation and Phase 8 validity gate)."""

    page_number: int
    extraction_method: Literal["llm_text", "llm_vision"]
    document_sub_section: str | None
    raw_value: str
    normalised_value: str
    contact_type: Literal["mobile", "email"]
    associated_person: str | None
    designation: str | None
    associated_organisation: str | None
    relation_to_proposal: RelationType
    matched_identity_name: str | None
    evidence_quote: str
    confidence: float
    is_visually_ambiguous: bool
    reasoning: str
    source_model: str
    initial_reading_value: str | None = None
    high_dpi_reading_value: str | None = None
    readings_agree: bool | None = None
    high_dpi_checked: bool = False
    has_evidence: bool = True
    needs_review: bool = False
    review_reason: str | None = None


@dataclass(frozen=True)
class PageFlags:
    page_number: int
    document_sub_section: str | None
    has_signature_block: bool
    has_seal_or_stamp: bool
    needs_high_res_seal_check: bool


@dataclass
class DocumentExtractionOutput:
    proposal_id: int
    document_id: int | None
    contacts: list[ExtractedContactRecord] = field(default_factory=list)
    page_flags: dict[int, PageFlags] = field(default_factory=dict)
    completed_pages: list[int] = field(default_factory=list)
    pending_pages: list[int] = field(default_factory=list)
    failed_pages: dict[int, str] = field(default_factory=dict)
    status: Literal["analyzed", "budget_exceeded", "partial_error"] = "analyzed"


def serialize_identity_for_prompt(profile: ProposalIdentityProfile) -> str:
    """Serialise only allowlisted non-phone ProposalIdentityProfile fields for LLM prompts."""
    payload = {
        "proposal_number": profile.proposal_number,
        "single_window_number": profile.single_window_number,
        "company_names": profile.company_names,
        "co_applicant_entities": profile.co_applicant_entities,
        "parent_organisations": profile.parent_organisations,
        "key_people": [
            {
                "name": person.name,
                "designation": person.designation,
                "role_type": person.role_type,
                "source_section": person.source_section,
            }
            for person in profile.key_people
        ],
        "known_emails": profile.known_emails,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)


def _canonical_mobile_digits(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) > 10:
        for prefix in ("0091", "91", "0"):
            if digits.startswith(prefix) and len(digits) - len(prefix) == 10:
                return digits[len(prefix):]
    return digits


def _should_verify_high_dpi(contact: ExtractedContactLLM) -> bool:
    return contact.contact_type == "mobile" and (
        contact.confidence < HIGH_DPI_CONFIDENCE_THRESHOLD or contact.is_visually_ambiguous
    )


def _build_record(
    *,
    contact: ExtractedContactLLM,
    page_number: int,
    method: Literal["llm_text", "llm_vision"],
    document_sub_section: str | None,
    source_model: str,
    page_text: str | None = None,
    high_dpi: DigitVerificationResult | None = None,
) -> ExtractedContactRecord:
    evidence_quote = (contact.evidence_quote or "").strip()
    has_evidence = bool(evidence_quote)
    needs_review = False
    review_reason: str | None = None

    if not has_evidence:
        needs_review = True
        review_reason = "missing_evidence_quote"
    elif page_text is not None:
        # Digital text grounding check: flag (do not silently accept) ungrounded quotes.
        if evidence_quote.lower() not in page_text.lower():
            collapsed_quote = " ".join(evidence_quote.split()).lower()
            collapsed_page = " ".join(page_text.split()).lower()
            if collapsed_quote not in collapsed_page:
                has_evidence = False
                needs_review = True
                review_reason = "evidence_quote_not_found_in_page_text"

    initial_reading: str | None = contact.raw_value if method == "llm_vision" and contact.contact_type == "mobile" else None
    high_dpi_reading: str | None = None
    readings_agree: bool | None = None
    high_dpi_checked = False

    if high_dpi is not None:
        high_dpi_checked = True
        high_dpi_reading = high_dpi.raw_value
        init_digits = _canonical_mobile_digits(contact.raw_value or contact.normalised_value)
        hd_digits = _canonical_mobile_digits(high_dpi.raw_value or high_dpi.normalised_value)
        readings_agree = bool(init_digits) and init_digits == hd_digits
        if not readings_agree:
            # Never auto-select one reading over the other; preserve both for review.
            needs_review = True
            review_reason = "initial_and_300dpi_readings_disagree"

    return ExtractedContactRecord(
        page_number=page_number,
        extraction_method=method,
        document_sub_section=document_sub_section,
        raw_value=contact.raw_value,
        normalised_value=contact.normalised_value,
        contact_type=contact.contact_type,
        associated_person=contact.associated_person,
        designation=contact.designation,
        associated_organisation=contact.associated_organisation,
        relation_to_proposal=contact.relation_to_proposal,
        matched_identity_name=contact.matched_identity_name,
        evidence_quote=evidence_quote,
        confidence=contact.confidence,
        is_visually_ambiguous=contact.is_visually_ambiguous,
        reasoning=contact.reasoning,
        source_model=source_model,
        initial_reading_value=initial_reading,
        high_dpi_reading_value=high_dpi_reading,
        readings_agree=readings_agree,
        high_dpi_checked=high_dpi_checked,
        has_evidence=has_evidence,
        needs_review=needs_review,
        review_reason=review_reason,
    )


async def extract_contacts_text_page(
    *,
    page_number: int,
    page_text: str,
    identity_profile: ProposalIdentityProfile,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
    sub_section_id: str | None = None,
) -> tuple[list[ExtractedContactRecord], PageFlags]:
    """Extract contacts from a single digital PDF page using the configured text model."""
    identity_json = serialize_identity_for_prompt(identity_profile)
    user_text = (
        f"Page number: {page_number}\n"
        f"Sub-section hint: {sub_section_id or 'unknown'}\n\n"
        f"ProposalIdentityProfile (non-phone fields only):\n{identity_json}\n\n"
        f"Page text:\n{page_text}"
    )
    llm_result = await client.extract_structured_text(
        stage="contact_text",
        system_prompt=TEXT_EXTRACTION_SYSTEM_PROMPT,
        user_text=user_text,
        schema=PageExtractionResult,
        proposal_id=proposal_id,
        document_id=document_id,
    )
    parsed = llm_result.parsed
    resolved_sub = parsed.document_sub_section or sub_section_id
    records = [
        _build_record(
            contact=c,
            page_number=page_number,
            method="llm_text",
            document_sub_section=resolved_sub,
            source_model=llm_result.model,
            page_text=page_text,
        )
        for c in parsed.contacts
        if (c.raw_value or "").strip()
    ]
    flags = PageFlags(
        page_number=page_number,
        document_sub_section=resolved_sub,
        has_signature_block=parsed.has_signature_block,
        has_seal_or_stamp=parsed.has_seal_or_stamp,
        needs_high_res_seal_check=parsed.needs_high_res_seal_check,
    )
    return records, flags


async def verify_mobile_digits_high_dpi(
    *,
    pdf_path: str | Path,
    page_number: int,
    contact: ExtractedContactLLM,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
) -> DigitVerificationResult:
    """Re-render a scanned page at 300 DPI and verify an uncertain mobile reading."""
    png_bytes = await asyncio.to_thread(
        render_page_png, pdf_path, page_number, dpi=HIGH_DPI_VERIFICATION_DPI
    )
    context_hint = (
        f"Page number: {page_number}\n"
        f"Associated person hint: {contact.associated_person or 'unknown'}\n"
        f"Field context quote: {(contact.evidence_quote or '')[:200]}\n"
        "Read the exact mobile number digits visible in this 300-DPI image."
    )
    result = await client.extract_structured_vision(
        stage="digit_verify_vision",
        system_prompt=DIGIT_VERIFY_SYSTEM_PROMPT,
        user_text=context_hint,
        images=[ImageInput(data=png_bytes, media_type="image/png", detail="high")],
        schema=DigitVerificationResult,
        proposal_id=proposal_id,
        document_id=document_id,
    )
    return result.parsed


async def extract_contacts_vision_page(
    *,
    pdf_path: str | Path,
    page_number: int,
    identity_profile: ProposalIdentityProfile,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
    sub_section_id: str | None = None,
    detail: Literal["low", "high"] = "high",
    dpi: int = STANDARD_VISION_DPI,
) -> tuple[list[ExtractedContactRecord], PageFlags]:
    """Render a scanned/MRC page via PyMuPDF and extract contacts with the vision model."""
    png_bytes = await asyncio.to_thread(render_page_png, pdf_path, page_number, dpi=dpi)
    identity_json = serialize_identity_for_prompt(identity_profile)
    user_text = (
        f"Page number: {page_number}\n"
        f"Sub-section hint: {sub_section_id or 'unknown'}\n\n"
        f"ProposalIdentityProfile (non-phone fields only):\n{identity_json}\n\n"
        "Extract all visibly printed or written mobile numbers and email addresses."
    )
    llm_result = await client.extract_structured_vision(
        stage="contact_vision",
        system_prompt=VISION_EXTRACTION_SYSTEM_PROMPT,
        user_text=user_text,
        images=[ImageInput(data=png_bytes, media_type="image/png", detail=detail)],
        schema=PageExtractionResult,
        proposal_id=proposal_id,
        document_id=document_id,
    )
    parsed = llm_result.parsed
    resolved_sub = parsed.document_sub_section or sub_section_id
    records: list[ExtractedContactRecord] = []
    for contact in parsed.contacts:
        if not (contact.raw_value or "").strip():
            continue
        high_dpi: DigitVerificationResult | None = None
        if _should_verify_high_dpi(contact):
            high_dpi = await verify_mobile_digits_high_dpi(
                pdf_path=pdf_path,
                page_number=page_number,
                contact=contact,
                client=client,
                proposal_id=proposal_id,
                document_id=document_id,
            )
        records.append(
            _build_record(
                contact=contact,
                page_number=page_number,
                method="llm_vision",
                document_sub_section=resolved_sub,
                source_model=llm_result.model,
                high_dpi=high_dpi,
            )
        )
    flags = PageFlags(
        page_number=page_number,
        document_sub_section=resolved_sub,
        has_signature_block=parsed.has_signature_block,
        has_seal_or_stamp=parsed.has_seal_or_stamp,
        needs_high_res_seal_check=parsed.needs_high_res_seal_check,
    )
    return records, flags


def _read_page_text(pdf_path: str | Path, page_number: int) -> str:
    with pymupdf.open(Path(pdf_path)) as doc:
        return doc[page_number - 1].get_text("text", sort=True) or ""


async def extract_document_contacts(
    *,
    triage: DocumentTriageResult,
    identity_profile: ProposalIdentityProfile,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
    resume_pending_pages: list[int] | None = None,
) -> DocumentExtractionOutput:
    """Process all triaged text and vision candidate pages for one PDF.

    Respects `OpenAIClient`'s concurrency limit and atomic budget ledger. If
    `LLMBudgetExceededError` is raised, preserves completed results and records
    remaining unstarted pages in `pending_pages` with `status="budget_exceeded"`.
    """
    pdf_path = Path(triage.file_path)
    page_by_no = {p.page_number: p for p in triage.pages}
    text_set = set(triage.text_contact_candidates)
    vision_set = set(triage.vision_contact_candidates)

    planned_pages = sorted(text_set | vision_set)
    if resume_pending_pages is not None:
        pending_filter = set(resume_pending_pages)
        planned_pages = [p for p in planned_pages if p in pending_filter]

    output = DocumentExtractionOutput(proposal_id=proposal_id, document_id=document_id)
    remaining = set(planned_pages)
    budget_hit = False

    async def process_page(page_no: int) -> tuple[int, list[ExtractedContactRecord], PageFlags]:
        info = page_by_no[page_no]
        if page_no in text_set:
            text = await asyncio.to_thread(_read_page_text, pdf_path, page_no)
            records, flags = await extract_contacts_text_page(
                page_number=page_no,
                page_text=text,
                identity_profile=identity_profile,
                client=client,
                proposal_id=proposal_id,
                document_id=document_id,
                sub_section_id=info.sub_section_id,
            )
            return page_no, records, flags
        detail = info.recommended_detail or "high"
        records, flags = await extract_contacts_vision_page(
            pdf_path=pdf_path,
            page_number=page_no,
            identity_profile=identity_profile,
            client=client,
            proposal_id=proposal_id,
            document_id=document_id,
            sub_section_id=info.sub_section_id,
            detail=detail,
        )
        return page_no, records, flags

    tasks = [asyncio.create_task(process_page(p)) for p in planned_pages]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for page_no, res in zip(planned_pages, results):
        if isinstance(res, LLMBudgetExceededError):
            budget_hit = True
            continue
        if isinstance(res, LLMProcessingError):
            output.failed_pages[page_no] = type(res).__name__
            remaining.discard(page_no)
            continue
        if isinstance(res, BaseException):
            output.failed_pages[page_no] = type(res).__name__
            remaining.discard(page_no)
            continue
        _, records, flags = res
        output.contacts.extend(records)
        output.page_flags[page_no] = flags
        output.completed_pages.append(page_no)
        remaining.discard(page_no)

    output.completed_pages.sort()
    output.pending_pages = sorted(remaining)
    if budget_hit:
        output.status = "budget_exceeded"
    elif output.failed_pages:
        output.status = "partial_error"
    else:
        output.status = "analyzed"
    return output
