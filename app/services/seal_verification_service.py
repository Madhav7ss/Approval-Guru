"""Stage 4: Vision-based company/government seal and signature verification.

Inspects candidate pages identified by Phase 4 triage (plus optional Phase 5 page flags)
at 200 DPI using PyMuPDF's MRC-compatible renderer and the shared `OpenAIClient`.

IMPORTANT DISCLAIMERS:
- Visual detection of a digital signature appearance does NOT prove cryptographic
  authenticity or certificate validity.
- A PDF `/Sig` AcroForm field is treated strictly as a hint, never as verification.
- Visual seal/signature detection never establishes legal authenticity by itself.
- Seals are strictly scoped to their document sub-letter (`sub_section_id`) so a seal on
  one letter never validates contacts from an unrelated letter inside a bundled PDF.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError
from app.schemas.llm_extraction import ProposalIdentityProfile, SealVerificationResult
from app.services.contact_validation_service import ORG_MATCH_THRESHOLD, fuzzy_org_match_score
from app.services.llm_contact_service import PageFlags, serialize_identity_for_prompt
from app.services.openai_client import ImageInput, OpenAIClient
from app.services.page_triage_service import DocumentTriageResult, render_page_png

SEAL_VERIFICATION_DPI = 200
CRYPTO_DISCLAIMER = (
    "Visual detection confirms appearance only; it does not establish cryptographic "
    "signature authenticity or legal validity."
)
ScopeStatus = Literal["sealed", "signed_only", "no_seal", "needs_review"]

SEAL_VERIFICATION_SYSTEM_PROMPT = """\
You visually inspect one PARIVESH proposal PDF page (rendered at 200 DPI) for seals, stamps,
and signatures.
Rules:
1. Report ONLY what is visually present on the image. Never guess or assume a seal exists.
2. Distinguish clearly between:
   - has_company_seal: circular, oval, or rectangular rubber/ink/embossed seal or stamp of a
     company, trust, society, or organisation. (A plain printed "For Company / Authorized
     Signatory" text block WITHOUT an actual ink/embossed stamp is NOT a company seal.)
   - has_government_seal: stamp or emblem seal of a government department/authority (e.g.,
     SEIAA, SEAC, TNPCB, MoEFCC, Fire Dept, PWD, Municipality, District Office).
   - has_handwritten_signature: wet-ink / handwritten signature stroke.
   - has_digital_signature: visible digital signature appearance box/tick/text (note: visual
     appearance only, not cryptographic verification).
3. Transcribe readable seal_text exactly as visible, and set seal_matches_company=true only if
   the seal belongs to an organisation in the provided ProposalIdentityProfile (company_names,
   co_applicant_entities, or parent_organisations).
4. Extract signatory_name, signatory_designation, and signed_date when visible.
5. Describe exact position and appearance in visual_evidence (e.g., "Blue circular rubber
   stamp at bottom-right reading ...").
6. Never output phone numbers or mobile numbers.
"""


@dataclass(frozen=True)
class PageSealRecord:
    """Verified visual seal/signature metadata for a single page."""

    page_number: int
    sub_section_id: str | None
    result: SealVerificationResult
    org_match_verified: bool
    matched_organisation: str | None
    has_any_seal: bool
    has_any_signature: bool
    has_pdf_sig_field_hint: bool
    source_model: str
    disclaimer: str = CRYPTO_DISCLAIMER


@dataclass(frozen=True)
class SubSectionSealLookup:
    """Sub-letter-scoped seal evidence lookup result for downstream Phase 8 gating."""

    sub_section_id: str | None
    scope_status: ScopeStatus
    seal_record: PageSealRecord | None
    has_pdf_sig_field_hint: bool
    notes: tuple[str, ...] = ()
    disclaimer: str = CRYPTO_DISCLAIMER


@dataclass
class DocumentSealVerificationOutput:
    proposal_id: int
    document_id: int | None
    has_pdf_sig_field_hint: bool
    page_results: dict[int, PageSealRecord] = field(default_factory=dict)
    sub_section_results: dict[str, list[PageSealRecord]] = field(default_factory=dict)
    completed_pages: list[int] = field(default_factory=list)
    pending_pages: list[int] = field(default_factory=list)
    failed_pages: dict[int, str] = field(default_factory=dict)
    status: Literal["analyzed", "budget_exceeded", "partial_error"] = "analyzed"
    summary_record: PageSealRecord | None = None
    disclaimer: str = CRYPTO_DISCLAIMER


def _match_seal_org(
    seal_text: str | None,
    profile: ProposalIdentityProfile,
    *,
    threshold: float = ORG_MATCH_THRESHOLD,
) -> tuple[bool, str | None]:
    if not seal_text or not seal_text.strip():
        return False, None
    targets = [
        *profile.company_names,
        *profile.co_applicant_entities,
        *profile.parent_organisations,
    ]
    best_org: str | None = None
    best_score = 0.0
    for target in targets:
        score = fuzzy_org_match_score(seal_text, target)
        if score > best_score:
            best_score = score
            best_org = target
    if best_score >= threshold and best_org is not None:
        return True, best_org
    return False, None


def _best_record(records: Sequence[PageSealRecord]) -> PageSealRecord | None:
    if not records:
        return None
    return max(
        records,
        key=lambda r: (
            r.has_any_seal,
            r.org_match_verified or r.result.seal_matches_company,
            r.has_any_signature,
            r.result.confidence,
        ),
    )


def select_seal_candidate_pages(
    triage: DocumentTriageResult,
    *,
    page_flags: Mapping[int, PageFlags] | None = None,
    target_sub_sections: set[str] | None = None,
    max_pages: int | None = None,
) -> list[int]:
    """Select candidate pages for 200-DPI seal verification from triage + optional flags."""
    page_by_no = {p.page_number: p for p in triage.pages}
    candidates: set[int] = set(triage.seal_candidate_pages)
    if page_flags:
        for pno, flags in page_flags.items():
            if flags.has_signature_block or flags.has_seal_or_stamp or flags.needs_high_res_seal_check:
                if pno in page_by_no:
                    candidates.add(pno)

    if target_sub_sections is not None:
        candidates = {
            pno for pno in candidates
            if page_by_no.get(pno) is not None
            and page_by_no[pno].sub_section_id in target_sub_sections
        }

    ordered = sorted(pno for pno in candidates if pno in page_by_no)
    if max_pages is not None and max_pages >= 0 and len(ordered) > max_pages:
        if max_pages == 0:
            return []
        # Always preserve subsection end pages and document last page first.
        sub_ends = {s.end_page for s in triage.sub_sections}
        priority: list[int] = []
        for pno in ordered:
            if pno in sub_ends or pno == triage.page_count:
                priority.append(pno)
        remaining = [pno for pno in ordered if pno not in priority]
        ordered = sorted((priority + remaining)[:max_pages])
    return ordered


async def verify_seal_on_page(
    *,
    pdf_path: str | Path,
    page_number: int,
    identity_profile: ProposalIdentityProfile,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
    sub_section_id: str | None = None,
    has_pdf_sig_field_hint: bool = False,
    dpi: int = SEAL_VERIFICATION_DPI,
) -> PageSealRecord:
    """Render one page at 200 DPI and verify seals/signatures with the Vision model."""
    png_bytes = await asyncio.to_thread(render_page_png, pdf_path, page_number, dpi=dpi)
    identity_json = serialize_identity_for_prompt(identity_profile)
    user_text = (
        f"Page number: {page_number}\n"
        f"Sub-section hint: {sub_section_id or 'unknown'}\n"
        f"PDF /Sig field hint present (NOT proof of authenticity): {has_pdf_sig_field_hint}\n\n"
        f"ProposalIdentityProfile (non-phone fields only):\n{identity_json}\n\n"
        "Inspect this page carefully for company seals, government seals, handwritten "
        "signatures, and digital signature appearances."
    )
    llm_result = await client.extract_structured_vision(
        stage="seal_vision",
        system_prompt=SEAL_VERIFICATION_SYSTEM_PROMPT,
        user_text=user_text,
        images=[ImageInput(data=png_bytes, media_type="image/png", detail="high")],
        schema=SealVerificationResult,
        proposal_id=proposal_id,
        document_id=document_id,
    )
    parsed = llm_result.parsed
    org_verified, matched_org = _match_seal_org(parsed.seal_text, identity_profile)
    resolved_sub = sub_section_id or parsed.document_sub_section

    return PageSealRecord(
        page_number=page_number,
        sub_section_id=resolved_sub,
        result=parsed,
        org_match_verified=org_verified,
        matched_organisation=matched_org,
        has_any_seal=bool(parsed.has_company_seal or parsed.has_government_seal),
        has_any_signature=bool(parsed.has_handwritten_signature or parsed.has_digital_signature),
        has_pdf_sig_field_hint=has_pdf_sig_field_hint,
        source_model=llm_result.model,
        disclaimer=CRYPTO_DISCLAIMER,
    )


async def verify_document_seals(
    *,
    triage: DocumentTriageResult,
    identity_profile: ProposalIdentityProfile,
    client: OpenAIClient,
    proposal_id: int,
    document_id: int | None = None,
    page_flags: Mapping[int, PageFlags] | None = None,
    target_sub_sections: set[str] | None = None,
    resume_pending_pages: list[int] | None = None,
    max_pages: int | None = None,
) -> DocumentSealVerificationOutput:
    """Verify seals/signatures across candidate pages of a PDF, scoped per subsection.

    Preserves completed results and pending pages if `LLMBudgetExceededError` is raised.
    """
    pdf_path = Path(triage.file_path)
    page_by_no = {p.page_number: p for p in triage.pages}
    limit = max_pages if max_pages is not None else client.settings.max_vision_pages_per_doc
    planned_pages = select_seal_candidate_pages(
        triage,
        page_flags=page_flags,
        target_sub_sections=target_sub_sections,
        max_pages=limit,
    )
    if resume_pending_pages is not None:
        pending_filter = set(resume_pending_pages)
        planned_pages = [p for p in planned_pages if p in pending_filter]

    output = DocumentSealVerificationOutput(
        proposal_id=proposal_id,
        document_id=document_id,
        has_pdf_sig_field_hint=triage.has_pdf_sig_field,
    )
    remaining = set(planned_pages)
    budget_hit = False

    async def inspect_page(page_no: int) -> PageSealRecord:
        info = page_by_no[page_no]
        return await verify_seal_on_page(
            pdf_path=pdf_path,
            page_number=page_no,
            identity_profile=identity_profile,
            client=client,
            proposal_id=proposal_id,
            document_id=document_id,
            sub_section_id=info.sub_section_id,
            has_pdf_sig_field_hint=triage.has_pdf_sig_field,
        )

    tasks = [asyncio.create_task(inspect_page(p)) for p in planned_pages]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for page_no, res in zip(planned_pages, results):
        if isinstance(res, LLMBudgetExceededError):
            budget_hit = True
            continue
        if isinstance(res, (LLMProcessingError, BaseException)):
            output.failed_pages[page_no] = type(res).__name__
            remaining.discard(page_no)
            continue
        output.page_results[page_no] = res
        if res.sub_section_id:
            output.sub_section_results.setdefault(res.sub_section_id, []).append(res)
        output.completed_pages.append(page_no)
        remaining.discard(page_no)

    output.completed_pages.sort()
    output.pending_pages = sorted(remaining)
    output.summary_record = _best_record(list(output.page_results.values()))
    if budget_hit:
        output.status = "budget_exceeded"
    elif output.failed_pages:
        output.status = "partial_error"
    else:
        output.status = "analyzed"
    return output


def resolve_seal_for_contact(
    *,
    contact_page: int,
    contact_sub_section_id: str | None,
    triage: DocumentTriageResult,
    seal_output: DocumentSealVerificationOutput,
) -> SubSectionSealLookup:
    """Resolve seal evidence strictly within the contact's own document sub-section.

    A seal on page 2/3 applies to a contact on page 1 ONLY when both share the same
    verified `sub_section_id`. Uncertain or mismatched boundaries return `needs_review`.
    """
    notes: list[str] = []
    if seal_output.has_pdf_sig_field_hint:
        notes.append("pdf_sig_field_present_hint_only")

    sub_by_id = {s.sub_section_id: s for s in triage.sub_sections}
    if not contact_sub_section_id or contact_sub_section_id not in sub_by_id:
        notes.append("uncertain_subsection_boundary")
        return SubSectionSealLookup(
            sub_section_id=contact_sub_section_id,
            scope_status="needs_review",
            seal_record=None,
            has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    sub = sub_by_id[contact_sub_section_id]
    if not (sub.start_page <= contact_page <= sub.end_page):
        notes.append("contact_page_outside_subsection_range")
        return SubSectionSealLookup(
            sub_section_id=contact_sub_section_id,
            scope_status="needs_review",
            seal_record=None,
            has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    sub_records = seal_output.sub_section_results.get(contact_sub_section_id, [])
    pending_in_sub = [
        p for p in seal_output.pending_pages if sub.start_page <= p <= sub.end_page
    ]
    failed_in_sub = [
        p for p in seal_output.failed_pages if sub.start_page <= p <= sub.end_page
    ]

    best = _best_record(sub_records)
    if best is not None and best.has_any_seal:
        return SubSectionSealLookup(
            sub_section_id=contact_sub_section_id,
            scope_status="sealed",
            seal_record=best,
            has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    if pending_in_sub or failed_in_sub:
        notes.append("subsection_seal_verification_incomplete")
        return SubSectionSealLookup(
            sub_section_id=contact_sub_section_id,
            scope_status="needs_review",
            seal_record=best,
            has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    if best is not None and best.has_any_signature:
        notes.append("signed_without_circular_or_govt_seal")
        return SubSectionSealLookup(
            sub_section_id=contact_sub_section_id,
            scope_status="signed_only",
            seal_record=best,
            has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
            notes=tuple(notes),
            disclaimer=CRYPTO_DISCLAIMER,
        )

    return SubSectionSealLookup(
        sub_section_id=contact_sub_section_id,
        scope_status="no_seal",
        seal_record=best,
        has_pdf_sig_field_hint=seal_output.has_pdf_sig_field_hint,
        notes=tuple(notes),
        disclaimer=CRYPTO_DISCLAIMER,
    )
