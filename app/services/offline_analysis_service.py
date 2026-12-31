"""Phase 12: Offline proposal analysis service (no browser scraping).

Orchestrates already-downloaded proposal PDFs through Phases 3–9 services:
- Strictly allowlisted, zero-phone CAF identity profile construction (reused once saved).
- Zero-cost PyMuPDF page triage & priority-tier ordering (Tier 1 -> Tier 2 -> Tier 3).
- Two-layer SHA-256 cache reuse (Layer A document-intrinsic, Layer B identity-scoped).
- Atomic PostgreSQL-backed budget reservations and `budget_exceeded` checkpoint resume.
- Sub-section-scoped seal verification, deterministic validation, and validity gating.
- PII-free dry-run and post-analysis reporting (counts, token usage, USD costs only).

Never modifies or imports `pipeline_service.py` or browser/CAPTCHA code.
Never reads, passes, or compares CAF mobile or landline numbers.
"""
from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError
from app.models import (Applicant, ContactAssociation, DocumentSealVerification,
                        ExtractedContact, LLMUsageLog, Organisation, Proposal,
                        ProposalDocument)
from app.repositories import contact_repository, document_repository, proposal_repository
from app.repositories.budget_repository import PostgresBudgetLedger
from app.repositories.cache_repository import PostgresDocumentCacheStore
from app.schemas.llm_extraction import (PageExtractionResult, ProposalIdentityProfile,
                                        SealVerificationResult)
from app.services.caf_extraction_service import CafData
from app.services.contact_validation_service import validate_document_contacts
from app.services.identity_service import (IDENTITY_SYSTEM_PROMPT, build_allowlisted_caf_input,
                                           build_identity_profile,
                                           compute_identity_profile_hash)
from app.services.llm_contact_service import (TEXT_EXTRACTION_SYSTEM_PROMPT,
                                              VISION_EXTRACTION_SYSTEM_PROMPT,
                                              ExtractedContactRecord,
                                              extract_document_contacts)
from app.services.openai_client import (BudgetLedger, ImageInput, OpenAIClient,
                                        estimate_upper_bound_cost_usd)
from app.services.page_triage_service import (AssociationCacheEntry, AssociationCacheKey,
                                              CachedAssociation, CachedContactRaw,
                                              CopiedDocumentAnalysis, DocumentCacheEntry,
                                              DocumentCacheKey, DocumentCacheStore,
                                              DocumentTriageResult, compute_file_sha256,
                                              resolve_document_cache, triage_pdf)
from app.services.seal_verification_service import (CRYPTO_DISCLAIMER,
                                                    DocumentSealVerificationOutput,
                                                    PageSealRecord, _match_seal_org,
                                                    SEAL_VERIFICATION_SYSTEM_PROMPT,
                                                    select_seal_candidate_pages,
                                                    verify_document_seals)
from app.services.validity_gate_service import evaluate_document_contacts

_VALIDITY_STATUSES = ("valid", "needs_review", "unverified_no_seal", "irrelevant")
_PRIORITY_LETTER_KEYWORDS = ("undertaking", "covering letter", "cover letter")


def is_priority_contact_letter(
    document_name: str | None,
    file_name: str | None = "",
    description: str | None = "",
) -> bool:
    """Return True for Undertaking or Covering Letter PDFs (checked before all other docs)."""
    combined = f"{document_name or ''} {file_name or ''} {description or ''}".lower()
    return any(kw in combined for kw in _PRIORITY_LETTER_KEYWORDS)


async def verified_contact_types(
    sessions: async_sessionmaker[AsyncSession], proposal_id: int
) -> set[str]:
    """Return set of contact types (`'mobile'`, `'email'`) with at least one `valid` row."""
    async with sessions() as session:
        rows = (
            await session.execute(
                select(ExtractedContact.contact_type)
                .join(
                    ContactAssociation,
                    ContactAssociation.extracted_contact_id == ExtractedContact.id,
                )
                .where(
                    ExtractedContact.proposal_id == proposal_id,
                    ContactAssociation.validity_status == "valid",
                )
                .distinct()
            )
        ).scalars().all()
    return set(rows)


async def has_verified_mobile_and_email(
    sessions: async_sessionmaker[AsyncSession], proposal_id: int
) -> bool:
    """Return True when the proposal already has at least one `valid` mobile AND `valid` email."""
    found = await verified_contact_types(sessions, proposal_id)
    return "mobile" in found and "email" in found


@dataclass(frozen=True)
class DocumentDryRunSummary:
    document_id: int
    document_name: str
    file_name: str
    status: str  # ready | duplicate_in_proposal | skipped_non_pdf | missing_file | error
    tier: int | None = None
    file_sha256: str | None = None
    page_count: int = 0
    text_candidates: int = 0
    vision_candidates: int = 0
    deferred_vision_pages: int = 0
    mrc_pages: int = 0
    seal_candidates: int = 0
    has_pdf_sig_field: bool = False
    duplicate_of_document_id: int | None = None
    estimated_upper_bound_usd: float = 0.0
    note: str = ""


@dataclass
class ProposalDryRunReport:
    proposal_id: int
    proposal_number: str | None
    single_window_number: str | None
    organisation_name: str | None
    budget_limit_usd: float
    identity_estimated_upper_bound_usd: float
    documents: list[DocumentDryRunSummary] = field(default_factory=list)
    total_pdfs: int = 0
    duplicate_pdfs: int = 0
    non_pdf_skipped: int = 0
    missing_files: int = 0
    error_files: int = 0
    total_pages: int = 0
    total_text_candidates: int = 0
    total_vision_candidates: int = 0
    total_deferred_vision_pages: int = 0
    total_mrc_pages: int = 0
    total_seal_candidates: int = 0
    total_estimated_upper_bound_usd: float = 0.0

    @property
    def fits_within_budget(self) -> bool:
        return self.total_estimated_upper_bound_usd <= self.budget_limit_usd + 1e-12


@dataclass
class ProposalAnalysisReport:
    proposal_id: int
    proposal_number: str | None
    single_window_number: str | None
    processing_status: str
    budget_limit_usd: float
    total_docs: int = 0
    analyzed_docs: int = 0
    skipped_already_analyzed: int = 0
    skipped_non_pdf: int = 0
    missing_files: int = 0
    cache_hits_layer_a_only: int = 0
    cache_hits_layer_a_and_b: int = 0
    budget_exceeded_docs: int = 0
    partial_error_docs: int = 0
    failed_docs: int = 0
    stopped_early_applicant_verified: bool = False
    stopped_early_contacts_found: bool = False
    validity_counts: dict[str, int] = field(
        default_factory=lambda: {status: 0 for status in _VALIDITY_STATUSES}
    )
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    committed_cost_usd: float = 0.0
    uncertain_cost_usd: float = 0.0
    reserved_cost_usd: float = 0.0
    effective_spend_usd: float = 0.0

    @property
    def remaining_budget_usd(self) -> float:
        return max(0.0, self.budget_limit_usd - self.effective_spend_usd)


def _validate_budget_value(value: float | None) -> float:
    if value is None or not math.isfinite(value) or value <= 0:
        raise LLMBudgetExceededError(
            "MAX_LLM_COST_PER_PROPOSAL_USD must be a finite positive number"
        )
    return float(value)


def _effective_settings(base: Settings, max_budget_usd: float | None) -> Settings:
    if max_budget_usd is None:
        _validate_budget_value(base.max_llm_cost_per_proposal_usd)
        return base
    validated = _validate_budget_value(max_budget_usd)
    return base.model_copy(update={"max_llm_cost_per_proposal_usd": validated})


def _build_non_phone_caf_data(
    *,
    proposal_row: dict,
    applicant_row: dict | None,
    organisation_row: dict | None,
) -> CafData:
    """Build CafData strictly from non-phone fields; mobile/landline are never loaded."""
    proposal_data = {
        k: v
        for k, v in (
            ("proposal_number", proposal_row.get("proposal_number")),
            ("single_window_number", proposal_row.get("single_window_number")),
            ("project_name", proposal_row.get("project_name")),
            ("sector", proposal_row.get("sector")),
            ("state", proposal_row.get("state")),
            ("district", proposal_row.get("district")),
            ("submission_date", proposal_row.get("submission_date")),
        )
        if v
    }
    org_data: dict = {}
    if organisation_row:
        for key in ("organisation_name", "address", "email"):
            if organisation_row.get(key):
                org_data[key] = organisation_row[key]
    elif proposal_row.get("organisation_name"):
        org_data["organisation_name"] = proposal_row["organisation_name"]

    app_data: dict = {}
    if applicant_row:
        for key in ("applicant_name", "designation", "address", "email"):
            if applicant_row.get(key):
                app_data[key] = applicant_row[key]

    return CafData(proposal=proposal_data, organisation=org_data, applicant=app_data)


def _draft_profile_for_dry_run(caf: CafData) -> ProposalIdentityProfile:
    """Zero-LLM identity hint strictly for local dry-run keyword triage."""
    companies: list[str] = []
    if caf.organisation.get("organisation_name"):
        companies.append(caf.organisation["organisation_name"])
    known_emails: list[str] = []
    for email in (caf.organisation.get("email"), caf.applicant.get("email")):
        if email and email.strip().lower() not in known_emails:
            known_emails.append(email.strip().lower())
    return ProposalIdentityProfile(
        proposal_number=caf.proposal.get("proposal_number"),
        single_window_number=caf.proposal.get("single_window_number"),
        company_names=companies,
        known_emails=known_emails,
    )


async def _load_base_proposal_bundle(
    sessions: async_sessionmaker[AsyncSession], proposal_id: int
) -> tuple[dict, dict | None, dict | None, list[dict]]:
    """Select ONLY revision-0002-compatible, non-phone columns.

    Safe to call on both Alembic revision `0002` and `0003`.
    """
    async with sessions() as session:
        prop_row = (
            await session.execute(
                select(
                    Proposal.id,
                    Proposal.portal_proposal_id,
                    Proposal.proposal_number,
                    Proposal.single_window_number,
                    Proposal.project_name,
                    Proposal.organisation_name,
                    Proposal.state,
                    Proposal.district,
                    Proposal.sector,
                    Proposal.proposal_status,
                    Proposal.submission_date,
                ).where(Proposal.id == proposal_id)
            )
        ).mappings().first()
        if prop_row is None:
            raise ValueError(f"Proposal {proposal_id} not found")

        app_row = (
            await session.execute(
                select(
                    Applicant.applicant_name,
                    Applicant.designation,
                    Applicant.email,
                    Applicant.address,
                ).where(Applicant.proposal_id == proposal_id)
            )
        ).mappings().first()

        org_row = (
            await session.execute(
                select(
                    Organisation.organisation_name,
                    Organisation.email,
                    Organisation.address,
                ).where(Organisation.proposal_id == proposal_id)
            )
        ).mappings().first()

        doc_rows = (
            await session.execute(
                select(
                    ProposalDocument.id,
                    ProposalDocument.proposal_id,
                    ProposalDocument.section,
                    ProposalDocument.document_name,
                    ProposalDocument.file_name,
                    ProposalDocument.document_type,
                    ProposalDocument.file_path,
                    ProposalDocument.page_count,
                )
                .where(ProposalDocument.proposal_id == proposal_id)
                .order_by(ProposalDocument.id)
            )
        ).mappings().all()

    return (
        dict(prop_row),
        dict(app_row) if app_row else None,
        dict(org_row) if org_row else None,
        [dict(r) for r in doc_rows],
    )


async def list_proposal_ids(sessions: async_sessionmaker[AsyncSession]) -> list[int]:
    async with sessions() as session:
        return list(await session.scalars(select(Proposal.id).order_by(Proposal.id)))


def _read_page_texts(pdf_path: str | Path, page_numbers: list[int] | None = None) -> dict[int, str]:
    texts: dict[int, str] = {}
    with pymupdf.open(Path(pdf_path)) as doc:
        targets = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
        for pno in targets:
            if 1 <= pno <= doc.page_count:
                texts[pno] = doc[pno - 1].get_text("text", sort=True) or ""
    return texts


def _is_pdf_doc(doc_type: str | None, file_name: str | None, file_path: str | None) -> bool:
    if (doc_type or "").lower() == "pdf":
        return True
    for candidate in (file_name, file_path):
        if candidate and candidate.lower().endswith(".pdf"):
            return True
    return False


def _serialise_seal_record(rec: PageSealRecord) -> dict:
    return {
        "page_number": rec.page_number,
        "sub_section_id": rec.sub_section_id,
        "result": rec.result.model_dump(),
        "org_match_verified": rec.org_match_verified,
        "matched_organisation": rec.matched_organisation,
        "has_any_seal": rec.has_any_seal,
        "has_any_signature": rec.has_any_signature,
        "has_pdf_sig_field_hint": rec.has_pdf_sig_field_hint,
        "source_model": rec.source_model,
        "disclaimer": rec.disclaimer,
    }


def _deserialise_seal_record(
    data: dict,
    *,
    identity_profile: ProposalIdentityProfile,
    recompute_org_match: bool,
) -> PageSealRecord:
    parsed = SealVerificationResult.model_validate(data["result"])
    if recompute_org_match:
        org_verified, matched_org = _match_seal_org(parsed.seal_text, identity_profile)
    else:
        org_verified = bool(data.get("org_match_verified", False))
        matched_org = data.get("matched_organisation")
    return PageSealRecord(
        page_number=int(data["page_number"]),
        sub_section_id=data.get("sub_section_id"),
        result=parsed,
        org_match_verified=org_verified,
        matched_organisation=matched_org,
        has_any_seal=bool(parsed.has_company_seal or parsed.has_government_seal),
        has_any_signature=bool(parsed.has_handwritten_signature or parsed.has_digital_signature),
        has_pdf_sig_field_hint=bool(data.get("has_pdf_sig_field_hint", False)),
        source_model=str(data.get("source_model", "")),
        disclaimer=str(data.get("disclaimer", CRYPTO_DISCLAIMER)),
    )


def _rebuild_seal_output(
    *,
    proposal_id: int,
    document_id: int,
    triage: DocumentTriageResult,
    seal_results: list[dict],
    identity_profile: ProposalIdentityProfile,
    recompute_org_match: bool,
) -> DocumentSealVerificationOutput:
    out = DocumentSealVerificationOutput(
        proposal_id=proposal_id,
        document_id=document_id,
        has_pdf_sig_field_hint=triage.has_pdf_sig_field,
    )
    records = [
        _deserialise_seal_record(
            item,
            identity_profile=identity_profile,
            recompute_org_match=recompute_org_match,
        )
        for item in seal_results
    ]
    for rec in records:
        out.page_results[rec.page_number] = rec
        if rec.sub_section_id:
            out.sub_section_results.setdefault(rec.sub_section_id, []).append(rec)
        out.completed_pages.append(rec.page_number)
    out.completed_pages.sort()
    if records:
        out.summary_record = max(
            records,
            key=lambda r: (
                r.has_any_seal,
                r.org_match_verified or r.result.seal_matches_company,
                r.has_any_signature,
                r.result.confidence,
            ),
        )
    return out


async def _dry_run_single_document(
    doc_row: dict,
    *,
    settings: Settings,
    identity_profile: ProposalIdentityProfile,
    seen_sha: dict[str, int],
) -> DocumentDryRunSummary:
    doc_id = int(doc_row["id"])
    doc_name = doc_row["document_name"] or ""
    file_name = doc_row["file_name"] or ""
    file_path_raw = doc_row.get("file_path")

    if not _is_pdf_doc(doc_row.get("document_type"), file_name, file_path_raw):
        return DocumentDryRunSummary(
            document_id=doc_id,
            document_name=doc_name,
            file_name=file_name,
            status="skipped_non_pdf",
            note=f"type={doc_row.get('document_type') or 'unknown'}",
        )
    if not file_path_raw or not Path(file_path_raw).is_file():
        return DocumentDryRunSummary(
            document_id=doc_id,
            document_name=doc_name,
            file_name=file_name,
            status="missing_file",
            note="file_path missing on disk",
        )

    pdf_path = Path(file_path_raw)
    try:
        sha = await asyncio.to_thread(compute_file_sha256, pdf_path)
    except Exception as exc:
        return DocumentDryRunSummary(
            document_id=doc_id,
            document_name=doc_name,
            file_name=file_name,
            status="error",
            note=f"hash_error={type(exc).__name__}",
        )

    if sha in seen_sha:
        return DocumentDryRunSummary(
            document_id=doc_id,
            document_name=doc_name,
            file_name=file_name,
            status="duplicate_in_proposal",
            file_sha256=sha,
            duplicate_of_document_id=seen_sha[sha],
            note=f"reuses cache from doc {seen_sha[sha]}",
        )

    try:
        triage = await asyncio.to_thread(
            triage_pdf,
            pdf_path,
            document_name=doc_name,
            file_name=file_name,
            max_vision_pages=settings.max_vision_pages_per_doc,
            identity_profile=identity_profile,
            file_sha256=sha,
        )
    except Exception as exc:
        return DocumentDryRunSummary(
            document_id=doc_id,
            document_name=doc_name,
            file_name=file_name,
            status="error",
            file_sha256=sha,
            note=f"triage_error={type(exc).__name__}",
        )

    seen_sha[sha] = doc_id
    page_by_no = {p.page_number: p for p in triage.pages}
    seal_candidates = select_seal_candidate_pages(
        triage, max_pages=settings.max_vision_pages_per_doc
    )

    page_texts = await asyncio.to_thread(_read_page_texts, pdf_path, triage.text_contact_candidates)
    upper_bound = 0.0
    in_rate = settings.openai_input_cost_per_1m_usd
    out_rate = settings.openai_output_cost_per_1m_usd
    max_out = settings.llm_max_output_tokens

    for pno in triage.text_contact_candidates:
        upper_bound += estimate_upper_bound_cost_usd(
            system_prompt=TEXT_EXTRACTION_SYSTEM_PROMPT,
            user_text=page_texts.get(pno, ""),
            images=(),
            max_output_tokens=max_out,
            input_rate_per_1m=in_rate,
            output_rate_per_1m=out_rate,
            schema=PageExtractionResult,
        )
    for pno in triage.vision_contact_candidates:
        detail = page_by_no[pno].recommended_detail or "high"
        upper_bound += estimate_upper_bound_cost_usd(
            system_prompt=VISION_EXTRACTION_SYSTEM_PROMPT,
            user_text=f"Page number: {pno}",
            images=(ImageInput(data=b"", detail=detail),),
            max_output_tokens=max_out,
            input_rate_per_1m=in_rate,
            output_rate_per_1m=out_rate,
            schema=PageExtractionResult,
        )
    for pno in seal_candidates:
        upper_bound += estimate_upper_bound_cost_usd(
            system_prompt=SEAL_VERIFICATION_SYSTEM_PROMPT,
            user_text=f"Page number: {pno}",
            images=(ImageInput(data=b"", detail="high"),),
            max_output_tokens=max_out,
            input_rate_per_1m=in_rate,
            output_rate_per_1m=out_rate,
            schema=SealVerificationResult,
        )

    mrc_pages = sum(1 for p in triage.pages if p.has_mrc_layer)
    return DocumentDryRunSummary(
        document_id=doc_id,
        document_name=doc_name,
        file_name=file_name,
        status="ready",
        tier=triage.tier,
        file_sha256=sha,
        page_count=triage.page_count,
        text_candidates=len(triage.text_contact_candidates),
        vision_candidates=len(triage.vision_contact_candidates),
        deferred_vision_pages=len(triage.deferred_vision_pages),
        mrc_pages=mrc_pages,
        seal_candidates=len(seal_candidates),
        has_pdf_sig_field=triage.has_pdf_sig_field,
        estimated_upper_bound_usd=upper_bound,
    )


async def dry_run_proposal(
    sessions: async_sessionmaker[AsyncSession],
    proposal_id: int,
    *,
    settings: Settings,
    max_budget_usd: float | None = None,
) -> ProposalDryRunReport:
    """Zero-API-call, zero-DB-write dry-run compatible with Alembic `0002` and `0003`."""
    eff_settings = _effective_settings(settings, max_budget_usd)
    budget_limit = _validate_budget_value(eff_settings.max_llm_cost_per_proposal_usd)

    prop_row, app_row, org_row, doc_rows = await _load_base_proposal_bundle(sessions, proposal_id)
    caf = _build_non_phone_caf_data(
        proposal_row=prop_row, applicant_row=app_row, organisation_row=org_row
    )
    allowlisted = build_allowlisted_caf_input(caf)
    id_upper = estimate_upper_bound_cost_usd(
        system_prompt=IDENTITY_SYSTEM_PROMPT,
        user_text=json.dumps(allowlisted, ensure_ascii=False, sort_keys=True),
        images=(),
        max_output_tokens=eff_settings.llm_max_output_tokens,
        input_rate_per_1m=eff_settings.openai_input_cost_per_1m_usd,
        output_rate_per_1m=eff_settings.openai_output_cost_per_1m_usd,
        schema=ProposalIdentityProfile,
    )
    draft_profile = _draft_profile_for_dry_run(caf)

    seen_sha: dict[str, int] = {}
    doc_summaries: list[DocumentDryRunSummary] = []
    for row in doc_rows:
        summary = await _dry_run_single_document(
            row, settings=eff_settings, identity_profile=draft_profile, seen_sha=seen_sha
        )
        doc_summaries.append(summary)

    report = ProposalDryRunReport(
        proposal_id=proposal_id,
        proposal_number=prop_row.get("proposal_number"),
        single_window_number=prop_row.get("single_window_number"),
        organisation_name=prop_row.get("organisation_name"),
        budget_limit_usd=budget_limit,
        identity_estimated_upper_bound_usd=id_upper,
        documents=doc_summaries,
    )
    for d in doc_summaries:
        if d.status == "ready":
            report.total_pdfs += 1
            report.total_pages += d.page_count
            report.total_text_candidates += d.text_candidates
            report.total_vision_candidates += d.vision_candidates
            report.total_deferred_vision_pages += d.deferred_vision_pages
            report.total_mrc_pages += d.mrc_pages
            report.total_seal_candidates += d.seal_candidates
            report.total_estimated_upper_bound_usd += d.estimated_upper_bound_usd
        elif d.status == "duplicate_in_proposal":
            report.total_pdfs += 1
            report.duplicate_pdfs += 1
        elif d.status == "skipped_non_pdf":
            report.non_pdf_skipped += 1
        elif d.status == "missing_file":
            report.missing_files += 1
        elif d.status == "error":
            report.error_files += 1
    report.total_estimated_upper_bound_usd += id_upper
    return report


def format_dry_run_report(report: ProposalDryRunReport) -> str:
    """Render a PII-free dry-run summary report."""
    lines = [
        f"=== DRY-RUN: Proposal #{report.proposal_id} "
        f"({report.proposal_number or 'N/A'} | {report.single_window_number or 'N/A'}) ===",
        f"Organisation: {report.organisation_name or 'N/A'}",
        f"Budget cap: ${report.budget_limit_usd:.2f} | "
        f"Upper-bound est. (incl. identity): ${report.total_estimated_upper_bound_usd:.4f} | "
        f"Fits cap: {'YES' if report.fits_within_budget else 'NO (will checkpoint cleanly as budget_exceeded)'}",
        f"Docs: {report.total_pdfs} PDFs ({report.duplicate_pdfs} duplicate), "
        f"{report.non_pdf_skipped} non-PDF skipped, {report.missing_files} missing, "
        f"{report.error_files} error",
        f"Pages: {report.total_pages} total | {report.total_text_candidates} text cand | "
        f"{report.total_vision_candidates} vision cand | "
        f"{report.total_deferred_vision_pages} deferred vision | "
        f"{report.total_mrc_pages} MRC | {report.total_seal_candidates} seal cand",
        f"Identity stage upper-bound: ${report.identity_estimated_upper_bound_usd:.4f}",
        "",
        "doc_id | status | tier | pages | txt | vis | def | mrc | seal | sha256 | upper_usd | file_name",
    ]
    for d in sorted(
        report.documents, key=lambda x: (x.tier if x.tier is not None else 99, x.document_id)
    ):
        sha_short = d.file_sha256[:12] if d.file_sha256 else "-"
        tier_str = str(d.tier) if d.tier is not None else "-"
        extra = f" ({d.note})" if d.note else ""
        lines.append(
            f"{d.document_id:>6} | {d.status:<21} | {tier_str:>4} | {d.page_count:>5} | "
            f"{d.text_candidates:>3} | {d.vision_candidates:>3} | {d.deferred_vision_pages:>3} | "
            f"{d.mrc_pages:>3} | {d.seal_candidates:>4} | {sha_short:<12} | "
            f"${d.estimated_upper_bound_usd:.4f} | {d.file_name}{extra}"
        )
    return "\n".join(lines)


async def _materialize_cache_hit(
    sessions: async_sessionmaker[AsyncSession],
    *,
    proposal_id: int,
    document_id: int,
    cached: CopiedDocumentAnalysis,
    identity_profile: ProposalIdentityProfile,
    identity_profile_hash: str,
    settings: Settings,
) -> bool:
    """Persist a Layer A+B cache hit bound to target proposal/document FKs."""
    seal_output = _rebuild_seal_output(
        proposal_id=proposal_id,
        document_id=document_id,
        triage=cached.triage,
        seal_results=cached.seal_results,
        identity_profile=identity_profile,
        recompute_org_match=False,
    )
    assoc_by_key = {
        (a.association.normalised_value, a.association.page_number): a.association
        for a in cached.associations
    }
    async with sessions() as session, session.begin():
        await document_repository.update_triage_and_cache_meta(
            session,
            document_id,
            file_sha256=cached.triage.file_sha256,
            document_tier=cached.triage.tier,
            has_pdf_sig_field=cached.triage.has_pdf_sig_field,
            extraction_version=settings.extraction_version,
            prompt_version=settings.prompt_version,
            schema_version=settings.schema_version,
            cache_source_document_id=cached.cache_source_document_id,
            cached_identity_profile_hash=identity_profile_hash,
        )
        await document_repository.replace_seal_verifications(
            session,
            document_id,
            list(seal_output.page_results.values()),
            summary_record=seal_output.summary_record,
        )
        old = select(ExtractedContact.id).where(ExtractedContact.document_id == document_id)
        from sqlalchemy import delete

        await session.execute(
            delete(ContactAssociation).where(ContactAssociation.extracted_contact_id.in_(old))
        )
        await session.execute(
            delete(ExtractedContact).where(ExtractedContact.document_id == document_id)
        )
        found_valid_applicant = False
        for mc in cached.contacts:
            raw = mc.contact
            assoc = assoc_by_key.get((raw.normalised_value, raw.page_number))
            if assoc is None:
                continue
            reasons = [r.strip() for r in assoc.evidence_description.split("; ") if r.strip()]
            session.add(
                ExtractedContact(
                    proposal_id=proposal_id,
                    document_id=document_id,
                    contact_value=raw.raw_value,
                    normalised_value=raw.normalised_value,
                    contact_type=raw.contact_type,
                    page_number=raw.page_number,
                    char_start=raw.char_start,
                    char_end=raw.char_end,
                    surrounding_text=raw.surrounding_text or raw.evidence_quote,
                    extraction_method=raw.extraction_method,
                    initial_reading_value=raw.initial_reading_value,
                    high_dpi_reading_value=raw.high_dpi_reading_value,
                    readings_agree=raw.readings_agree,
                    document_sub_section=raw.document_sub_section,
                    evidence_verified=None,
                    association=ContactAssociation(
                        associated_person_name=assoc.associated_person_name,
                        associated_designation=assoc.associated_designation,
                        associated_organisation=assoc.associated_organisation,
                        association_category=assoc.association_category,
                        confidence_level=assoc.confidence_level,
                        confidence_score=assoc.confidence_score,
                        evidence_description=assoc.evidence_description,
                        evidence_text=assoc.evidence_text,
                        verification_status=assoc.verification_status,
                        validity_status=assoc.validity_status,
                        matched_identity_name=assoc.matched_identity_name,
                        document_sub_section=assoc.document_sub_section,
                        is_document_sealed=assoc.is_document_sealed,
                        seal_page_number=assoc.seal_page_number,
                        decision_reasons=reasons or None,
                        llm_model=assoc.llm_model,
                        llm_reasoning=assoc.llm_reasoning,
                    ),
                )
            )
            if (
                assoc.validity_status == "valid"
                and assoc.association_category == "Applicant Contact"
            ):
                found_valid_applicant = True
        await document_repository.update_page_checkpoints(
            session,
            document_id,
            llm_extraction_status="analyzed",
            completed_pages=sorted(cached.page_texts.keys()),
            pending_pages=[],
            seal_completed_pages=seal_output.completed_pages,
            seal_pending_pages=[],
        )
    return found_valid_applicant


def _contacts_from_layer_a(
    cached: CopiedDocumentAnalysis,
) -> list[ExtractedContactRecord]:
    """Rebuild conservative extraction records from Layer A when identity hash differs.

    No proposal-specific associations are reused; contacts require review unless
    re-associated against the new proposal's identity profile.
    """
    records: list[ExtractedContactRecord] = []
    for mc in cached.contacts:
        raw = mc.contact
        method = "llm_vision" if raw.extraction_method == "llm_vision" else "llm_text"
        records.append(
            ExtractedContactRecord(
                page_number=raw.page_number,
                extraction_method=method,
                document_sub_section=raw.document_sub_section,
                raw_value=raw.raw_value,
                normalised_value=raw.normalised_value,
                contact_type=raw.contact_type,
                associated_person=None,
                designation=None,
                associated_organisation=None,
                relation_to_proposal="unknown",
                matched_identity_name=None,
                evidence_quote=raw.evidence_quote or raw.surrounding_text,
                confidence=0.0,
                is_visually_ambiguous=False,
                reasoning="layer_a_reuse_identity_hash_changed",
                source_model="cache_layer_a",
                initial_reading_value=raw.initial_reading_value,
                high_dpi_reading_value=raw.high_dpi_reading_value,
                readings_agree=raw.readings_agree,
                has_evidence=bool(raw.evidence_quote or raw.surrounding_text),
                needs_review=True,
                review_reason="identity_profile_hash_changed_requires_reassociation",
            )
        )
    return records


def _merge_page_list(existing: list[int] | None, new_pages: list[int]) -> list[int]:
    return sorted(set(existing or ()) | set(new_pages))


async def _upsert_gated_for_pages(
    session: AsyncSession,
    proposal_id: int,
    document_id: int,
    items,
    *,
    pages_to_replace: list[int],
) -> None:
    """Replace contacts only for `pages_to_replace`, preserving prior completed pages."""
    from sqlalchemy import delete

    if pages_to_replace:
        old_ids = select(ExtractedContact.id).where(
            ExtractedContact.document_id == document_id,
            ExtractedContact.page_number.in_(pages_to_replace),
        )
        await session.execute(
            delete(ContactAssociation).where(ContactAssociation.extracted_contact_id.in_(old_ids))
        )
        await session.execute(
            delete(ExtractedContact).where(
                ExtractedContact.document_id == document_id,
                ExtractedContact.page_number.in_(pages_to_replace),
            )
        )
    for item in items:
        c = item.contact
        d = item.decision
        session.add(
            ExtractedContact(
                proposal_id=proposal_id,
                document_id=document_id,
                contact_value=c.raw_value,
                normalised_value=c.normalised_value,
                contact_type=c.contact_type,
                page_number=c.page_number,
                char_start=0,
                char_end=0,
                surrounding_text=c.evidence_quote,
                extraction_method=c.extraction_method,
                initial_reading_value=c.initial_reading_value,
                high_dpi_reading_value=c.high_dpi_reading_value,
                readings_agree=c.readings_agree,
                document_sub_section=c.document_sub_section,
                evidence_verified=c.evidence_verified,
                association=ContactAssociation(
                    associated_person_name=c.associated_person,
                    associated_designation=c.designation,
                    associated_organisation=c.associated_organisation,
                    association_category=contact_repository._RELATION_TO_CATEGORY.get(
                        c.relation_to_proposal, "Unknown Association"
                    ),
                    confidence_level=contact_repository._confidence_level(c.confidence),
                    confidence_score=c.confidence,
                    evidence_description="; ".join(d.reasons) if d.reasons else c.reasoning,
                    evidence_text=c.evidence_quote,
                    verification_status=d.validity_status,
                    validity_status=d.validity_status,
                    matched_identity_name=c.matched_identity_name,
                    document_sub_section=d.sub_section_id,
                    is_document_sealed=d.is_document_sealed,
                    seal_page_number=d.seal_page_number,
                    relation_to_proposal=c.relation_to_proposal,
                    co_applicant_confirmed=c.co_applicant_confirmed,
                    name_match_score=c.name_match_score,
                    org_match_score=c.org_match_score,
                    decision_reasons=list(d.reasons),
                    decision_notes=list(d.notes),
                    llm_model=c.source_model,
                    llm_reasoning=c.reasoning,
                ),
            )
        )
    await session.flush()


async def _populate_report_metrics(
    sessions: async_sessionmaker[AsyncSession], report: ProposalAnalysisReport
) -> None:
    async with sessions() as session:
        counts = (
            await session.execute(
                select(ContactAssociation.validity_status, func.count())
                .join(
                    ExtractedContact,
                    ExtractedContact.id == ContactAssociation.extracted_contact_id,
                )
                .where(ExtractedContact.proposal_id == report.proposal_id)
                .group_by(ContactAssociation.validity_status)
            )
        ).all()
        for status, count in counts:
            report.validity_counts[status] = int(count)

        effective_expr = case(
            (LLMUsageLog.status == "committed", func.coalesce(LLMUsageLog.estimated_cost_usd, 0.0)),
            (LLMUsageLog.status.in_(("reserved", "uncertain")), LLMUsageLog.reserved_cost_usd),
            else_=0.0,
        )
        committed_expr = case(
            (LLMUsageLog.status == "committed", func.coalesce(LLMUsageLog.estimated_cost_usd, 0.0)),
            else_=0.0,
        )
        uncertain_expr = case(
            (LLMUsageLog.status == "uncertain", LLMUsageLog.reserved_cost_usd),
            else_=0.0,
        )
        reserved_expr = case(
            (LLMUsageLog.status == "reserved", LLMUsageLog.reserved_cost_usd),
            else_=0.0,
        )
        row = (
            await session.execute(
                select(
                    func.coalesce(func.sum(LLMUsageLog.input_tokens), 0),
                    func.coalesce(func.sum(LLMUsageLog.cached_input_tokens), 0),
                    func.coalesce(func.sum(LLMUsageLog.output_tokens), 0),
                    func.coalesce(func.sum(committed_expr), 0.0),
                    func.coalesce(func.sum(uncertain_expr), 0.0),
                    func.coalesce(func.sum(reserved_expr), 0.0),
                    func.coalesce(func.sum(effective_expr), 0.0),
                ).where(LLMUsageLog.proposal_id == report.proposal_id)
            )
        ).one()
        report.input_tokens = int(row[0] or 0)
        report.cached_input_tokens = int(row[1] or 0)
        report.output_tokens = int(row[2] or 0)
        report.committed_cost_usd = float(row[3] or 0.0)
        report.uncertain_cost_usd = float(row[4] or 0.0)
        report.reserved_cost_usd = float(row[5] or 0.0)
        report.effective_spend_usd = float(row[6] or 0.0)


async def _load_persisted_seal_records(
    sessions: async_sessionmaker[AsyncSession],
    document_id: int,
    identity_profile: ProposalIdentityProfile,
) -> dict[int, PageSealRecord]:
    async with sessions() as session:
        rows = await document_repository.list_seal_verifications(session, document_id)
    records: dict[int, PageSealRecord] = {}
    for row in rows:
        result = SealVerificationResult(
            page_number=row.page_number,
            document_sub_section=row.sub_section_id,
            has_company_seal=bool(row.has_company_seal),
            has_government_seal=bool(row.has_government_seal),
            has_handwritten_signature=bool(row.has_handwritten_signature),
            has_digital_signature=bool(row.has_digital_signature),
            seal_text=row.seal_text,
            seal_matches_company=bool(row.seal_matches_company),
            signatory_name=row.signatory_name,
            signatory_designation=row.signatory_designation,
            signed_date=row.signed_date,
            confidence=float(row.confidence),
            visual_evidence=row.visual_evidence or "",
        )
        org_verified, matched_org = _match_seal_org(result.seal_text, identity_profile)
        records[row.page_number] = PageSealRecord(
            page_number=row.page_number,
            sub_section_id=row.sub_section_id,
            result=result,
            org_match_verified=org_verified,
            matched_organisation=matched_org,
            has_any_seal=bool(result.has_company_seal or result.has_government_seal),
            has_any_signature=bool(
                result.has_handwritten_signature or result.has_digital_signature
            ),
            has_pdf_sig_field_hint=bool(row.has_pdf_sig_field_hint),
            source_model=row.llm_model or "",
            disclaimer=row.disclaimer or CRYPTO_DISCLAIMER,
        )
    return records


async def analyze_proposal(
    sessions: async_sessionmaker[AsyncSession],
    proposal_id: int,
    *,
    settings: Settings,
    client: OpenAIClient | None = None,
    ledger: BudgetLedger | None = None,
    cache_store: DocumentCacheStore | None = None,
    refresh: bool = False,
    max_budget_usd: float | None = None,
    only_priority_letters: bool = False,
    target_document_ids: set[int] | None = None,
) -> ProposalAnalysisReport:
    """Run full offline LLM analysis on already-downloaded PDFs (requires migration `0003`)."""
    eff_settings = _effective_settings(settings, max_budget_usd)
    budget_limit = _validate_budget_value(eff_settings.max_llm_cost_per_proposal_usd)

    active_ledger = ledger if ledger is not None else PostgresBudgetLedger(sessions)
    active_cache = cache_store if cache_store is not None else PostgresDocumentCacheStore(sessions)
    active_client = (
        client
        if client is not None
        else OpenAIClient(settings=eff_settings, ledger=active_ledger)
    )

    async with sessions() as session:
        proposal = await proposal_repository.get_full(session, proposal_id)
    if proposal is None:
        raise ValueError(f"Proposal {proposal_id} not found")

    report = ProposalAnalysisReport(
        proposal_id=proposal_id,
        proposal_number=proposal.proposal_number,
        single_window_number=proposal.single_window_number,
        processing_status=proposal.processing_status,
        budget_limit_usd=budget_limit,
        total_docs=len(proposal.documents),
    )

    # Stage 1: Build or reuse allowlisted non-phone identity profile.
    identity_profile: ProposalIdentityProfile
    profile_hash: str
    if proposal.identity_profile and proposal.identity_profile_hash and not refresh:
        identity_profile = ProposalIdentityProfile.model_validate(proposal.identity_profile)
        profile_hash = proposal.identity_profile_hash
    else:
        caf = _build_non_phone_caf_data(
            proposal_row={
                "proposal_number": proposal.proposal_number,
                "single_window_number": proposal.single_window_number,
                "project_name": proposal.project_name,
                "organisation_name": proposal.organisation_name,
                "state": proposal.state,
                "district": proposal.district,
                "sector": proposal.sector,
                "submission_date": proposal.submission_date,
            },
            applicant_row=(
                {
                    "applicant_name": proposal.applicant.applicant_name,
                    "designation": proposal.applicant.designation,
                    "address": proposal.applicant.address,
                    "email": proposal.applicant.email,
                }
                if proposal.applicant
                else None
            ),
            organisation_row=(
                {
                    "organisation_name": proposal.organisation.organisation_name,
                    "address": proposal.organisation.address,
                    "email": proposal.organisation.email,
                }
                if proposal.organisation
                else None
            ),
        )
        try:
            id_result = await build_identity_profile(
                caf, proposal_id=proposal_id, client=active_client
            )
        except LLMBudgetExceededError:
            async with sessions() as session, session.begin():
                await proposal_repository.set_processing_status(
                    session, proposal_id, "budget_exceeded",
                    error_message="Budget exceeded during identity profile stage",
                )
            report.processing_status = "budget_exceeded"
            await _populate_report_metrics(sessions, report)
            return report
        identity_profile = id_result.profile
        profile_hash = id_result.profile_hash
        async with sessions() as session, session.begin():
            await proposal_repository.save_identity_profile(
                session,
                proposal_id,
                profile=identity_profile.model_dump(),
                profile_hash=profile_hash,
                allowlisted_text=json.dumps(
                    id_result.allowlisted_input, ensure_ascii=False, sort_keys=True
                ),
            )

    # Pre-triage PDFs: ALWAYS run Undertaking / Covering Letter FIRST (priority 0),
    # then Tier 1 -> Tier 2 -> Tier 3.
    triaged_queue: list[tuple[int, int, ProposalDocument, DocumentTriageResult | None, str | None]] = []
    for doc in proposal.documents:
        if target_document_ids is not None and doc.id not in target_document_ids:
            continue
        if only_priority_letters and not is_priority_contact_letter(
            doc.document_name, doc.file_name, doc.description
        ):
            continue
        if not _is_pdf_doc(doc.document_type, doc.file_name, doc.file_path):
            report.skipped_non_pdf += 1
            continue
        if not doc.file_path or not Path(doc.file_path).is_file():
            report.missing_files += 1
            continue
        if doc.llm_extraction_status == "analyzed" and not refresh:
            report.skipped_already_analyzed += 1
            continue
        priority_rank = (
            0
            if is_priority_contact_letter(doc.document_name, doc.file_name, doc.description)
            else 1
        )
        try:
            sha = await asyncio.to_thread(compute_file_sha256, doc.file_path)
            triage = await asyncio.to_thread(
                triage_pdf,
                doc.file_path,
                document_name=doc.document_name or "",
                file_name=doc.file_name or "",
                max_vision_pages=eff_settings.max_vision_pages_per_doc,
                identity_profile=identity_profile,
                file_sha256=sha,
            )
            triaged_queue.append((priority_rank, triage.tier, doc, triage, None))
        except Exception as exc:
            triaged_queue.append((priority_rank, 99, doc, None, type(exc).__name__))

    triaged_queue.sort(key=lambda item: (item[0], item[1], item[2].id))

    budget_stopped = False
    has_doc_errors = False
    for _, _, doc, triage, triage_err in triaged_queue:
        if budget_stopped:
            report.budget_exceeded_docs += 1
            continue
        if triage is None:
            report.failed_docs += 1
            has_doc_errors = True
            async with sessions() as session, session.begin():
                await document_repository.update_page_checkpoints(
                    session, doc.id, llm_extraction_status="failed",
                    error_message=triage_err or "triage_failed",
                )
            continue

        # Check two-layer cache (unless --refresh was explicitly requested).
        cached: CopiedDocumentAnalysis | None = None
        if not refresh:
            cached = await resolve_document_cache(
                active_cache,
                file_sha256=triage.file_sha256,
                target_proposal_id=proposal_id,
                target_document_id=doc.id,
                settings=eff_settings,
                identity_profile_hash=profile_hash,
            )

        if cached is not None and cached.layer_a_hit and cached.layer_b_hit:
            found_valid_app = await _materialize_cache_hit(
                sessions,
                proposal_id=proposal_id,
                document_id=doc.id,
                cached=cached,
                identity_profile=identity_profile,
                identity_profile_hash=profile_hash,
                settings=eff_settings,
            )
            report.cache_hits_layer_a_and_b += 1
            report.analyzed_docs += 1
            if eff_settings.stop_when_mobile_and_email_found and await has_verified_mobile_and_email(
                sessions, proposal_id
            ):
                report.stopped_early_contacts_found = True
                break
            if eff_settings.stop_when_applicant_verified and found_valid_app:
                report.stopped_early_applicant_verified = True
                break
            continue

        # Layer A hit only: reuse triage, page texts, and seal vision results cleanly without
        # re-billing Vision/OCR, and NEVER leak another proposal's identity associations.
        if cached is not None and cached.layer_a_hit and not cached.layer_b_hit:
            page_texts = cached.page_texts
            seal_output = _rebuild_seal_output(
                proposal_id=proposal_id,
                document_id=doc.id,
                triage=triage,
                seal_results=cached.seal_results,
                identity_profile=identity_profile,
                recompute_org_match=True,
            )
            raw_records = _contacts_from_layer_a(cached)
            validated = validate_document_contacts(
                raw_records,
                identity_profile=identity_profile,
                document_id=doc.id,
                page_texts=page_texts,
            )
            gated = evaluate_document_contacts(
                contacts=validated.accepted,
                triage=triage,
                seal_output=seal_output,
                settings=eff_settings,
            )
            async with sessions() as session, session.begin():
                await document_repository.update_triage_and_cache_meta(
                    session,
                    doc.id,
                    file_sha256=triage.file_sha256,
                    document_tier=triage.tier,
                    has_pdf_sig_field=triage.has_pdf_sig_field,
                    extraction_version=eff_settings.extraction_version,
                    prompt_version=eff_settings.prompt_version,
                    schema_version=eff_settings.schema_version,
                    cache_source_document_id=cached.cache_source_document_id,
                    cached_identity_profile_hash=profile_hash,
                )
                await document_repository.replace_seal_verifications(
                    session,
                    doc.id,
                    list(seal_output.page_results.values()),
                    summary_record=seal_output.summary_record,
                )
                await contact_repository.replace_gated_for_document(
                    session, proposal_id, doc.id, gated
                )
                await document_repository.update_page_checkpoints(
                    session,
                    doc.id,
                    llm_extraction_status="analyzed",
                    completed_pages=sorted(page_texts.keys()),
                    pending_pages=[],
                    seal_completed_pages=seal_output.completed_pages,
                    seal_pending_pages=[],
                )
            report.cache_hits_layer_a_only += 1
            report.analyzed_docs += 1
            continue

        # Full execution (with checkpoint resume when previous status was `budget_exceeded`).
        is_resuming = doc.llm_extraction_status == "budget_exceeded" and not refresh
        resume_contact_pages = list(doc.pending_pages) if (is_resuming and doc.pending_pages) else None
        resume_seal_pages = (
            list(doc.seal_pending_pages) if (is_resuming and doc.seal_pending_pages) else None
        )
        prior_completed_contacts = list(doc.completed_pages) if is_resuming else []
        prior_completed_seals = list(doc.seal_completed_pages) if is_resuming else []

        try:
            extracted = await extract_document_contacts(
                triage=triage,
                identity_profile=identity_profile,
                client=active_client,
                proposal_id=proposal_id,
                document_id=doc.id,
                resume_pending_pages=resume_contact_pages,
            )
            merged_contact_done = _merge_page_list(
                prior_completed_contacts, extracted.completed_pages
            )

            # Persist completed contact pages immediately so resuming never loses or re-bills them.
            if extracted.status == "budget_exceeded":
                partial_texts = await asyncio.to_thread(
                    _read_page_texts, doc.file_path, extracted.completed_pages
                )
                partial_validated = validate_document_contacts(
                    extracted.contacts,
                    identity_profile=identity_profile,
                    document_id=doc.id,
                    page_texts=partial_texts,
                )
                empty_seals = DocumentSealVerificationOutput(
                    proposal_id=proposal_id,
                    document_id=doc.id,
                    has_pdf_sig_field_hint=triage.has_pdf_sig_field,
                    pending_pages=select_seal_candidate_pages(
                        triage, max_pages=eff_settings.max_vision_pages_per_doc
                    ),
                    status="budget_exceeded",
                )
                partial_gated = evaluate_document_contacts(
                    contacts=partial_validated.accepted,
                    triage=triage,
                    seal_output=empty_seals,
                    settings=eff_settings,
                )
                async with sessions() as session, session.begin():
                    await document_repository.update_triage_and_cache_meta(
                        session,
                        doc.id,
                        file_sha256=triage.file_sha256,
                        document_tier=triage.tier,
                        has_pdf_sig_field=triage.has_pdf_sig_field,
                        extraction_version=eff_settings.extraction_version,
                        prompt_version=eff_settings.prompt_version,
                        schema_version=eff_settings.schema_version,
                    )
                    if partial_gated:
                        await _upsert_gated_for_pages(
                            session, proposal_id, doc.id, partial_gated,
                            pages_to_replace=extracted.completed_pages,
                        )
                    await document_repository.update_page_checkpoints(
                        session,
                        doc.id,
                        llm_extraction_status="budget_exceeded",
                        completed_pages=merged_contact_done,
                        pending_pages=extracted.pending_pages,
                        seal_completed_pages=prior_completed_seals,
                        seal_pending_pages=(
                            resume_seal_pages
                            if resume_seal_pages is not None
                            else select_seal_candidate_pages(
                                triage, max_pages=eff_settings.max_vision_pages_per_doc
                            )
                        ),
                        error_message="Budget exceeded during contact extraction",
                    )
                report.budget_exceeded_docs += 1
                budget_stopped = True
                continue

            seal_output = await verify_document_seals(
                triage=triage,
                identity_profile=identity_profile,
                client=active_client,
                proposal_id=proposal_id,
                document_id=doc.id,
                page_flags=extracted.page_flags,
                resume_pending_pages=resume_seal_pages,
            )
            if is_resuming and prior_completed_seals:
                existing_seals = await _load_persisted_seal_records(
                    sessions, doc.id, identity_profile
                )
                for pno, rec in existing_seals.items():
                    if pno not in seal_output.page_results:
                        seal_output.page_results[pno] = rec
                        if rec.sub_section_id:
                            seal_output.sub_section_results.setdefault(
                                rec.sub_section_id, []
                            ).append(rec)
            merged_seal_done = _merge_page_list(
                prior_completed_seals, seal_output.completed_pages
            )

            page_texts = await asyncio.to_thread(_read_page_texts, doc.file_path)
            validated = validate_document_contacts(
                extracted.contacts,
                identity_profile=identity_profile,
                document_id=doc.id,
                page_texts=page_texts,
            )
            gated = evaluate_document_contacts(
                contacts=validated.accepted,
                triage=triage,
                seal_output=seal_output,
                settings=eff_settings,
            )

            if seal_output.status == "budget_exceeded":
                doc_status = "budget_exceeded"
                budget_stopped = True
                report.budget_exceeded_docs += 1
            elif extracted.status == "partial_error" or seal_output.status == "partial_error":
                doc_status = "partial_error"
                has_doc_errors = True
                report.partial_error_docs += 1
            else:
                doc_status = "analyzed"
                report.analyzed_docs += 1

            async with sessions() as session, session.begin():
                await document_repository.update_triage_and_cache_meta(
                    session,
                    doc.id,
                    file_sha256=triage.file_sha256,
                    document_tier=triage.tier,
                    has_pdf_sig_field=triage.has_pdf_sig_field,
                    extraction_version=eff_settings.extraction_version,
                    prompt_version=eff_settings.prompt_version,
                    schema_version=eff_settings.schema_version,
                    cached_identity_profile_hash=profile_hash,
                )
                await document_repository.replace_seal_verifications(
                    session,
                    doc.id,
                    list(seal_output.page_results.values()),
                    summary_record=seal_output.summary_record,
                )
                if is_resuming and prior_completed_contacts:
                    await _upsert_gated_for_pages(
                        session,
                        proposal_id,
                        doc.id,
                        gated,
                        pages_to_replace=extracted.completed_pages,
                    )
                else:
                    await contact_repository.replace_gated_for_document(
                        session, proposal_id, doc.id, gated
                    )
                await document_repository.update_page_checkpoints(
                    session,
                    doc.id,
                    llm_extraction_status=doc_status,
                    completed_pages=merged_contact_done,
                    pending_pages=extracted.pending_pages,
                    seal_completed_pages=merged_seal_done,
                    seal_pending_pages=seal_output.pending_pages,
                    error_message=(
                        "Budget exceeded during seal verification"
                        if doc_status == "budget_exceeded"
                        else None
                    ),
                )

            # Populate Layer A & B caches ONLY for cleanly completed, full-run documents.
            if doc_status == "analyzed" and not is_resuming:
                doc_key = DocumentCacheKey.from_settings(triage.file_sha256, eff_settings)
                await active_cache.put_document_entry(
                    DocumentCacheEntry(
                        key=doc_key,
                        source_proposal_id=proposal_id,
                        source_document_id=doc.id,
                        triage=triage,
                        page_texts=page_texts,
                        raw_contacts=[
                            CachedContactRaw(
                                raw_value=g.contact.raw_value,
                                normalised_value=g.contact.normalised_value,
                                contact_type=g.contact.contact_type,
                                page_number=g.contact.page_number,
                                extraction_method=g.contact.extraction_method,
                                surrounding_text=g.contact.evidence_quote,
                                evidence_quote=g.contact.evidence_quote,
                                document_sub_section=g.contact.document_sub_section,
                                initial_reading_value=g.contact.initial_reading_value,
                                high_dpi_reading_value=g.contact.high_dpi_reading_value,
                                readings_agree=g.contact.readings_agree,
                            )
                            for g in gated
                        ],
                        page_evidence={
                            g.contact.page_number: g.contact.evidence_quote
                            for g in gated
                            if g.contact.evidence_quote
                        },
                        seal_results=[
                            _serialise_seal_record(rec)
                            for rec in seal_output.page_results.values()
                        ],
                    )
                )
                await active_cache.put_association_entry(
                    AssociationCacheEntry(
                        key=AssociationCacheKey(
                            document_key=doc_key,
                            identity_profile_hash=profile_hash,
                        ),
                        source_proposal_id=proposal_id,
                        source_document_id=doc.id,
                        associations=[
                            CachedAssociation(
                                normalised_value=g.contact.normalised_value,
                                page_number=g.contact.page_number,
                                associated_person_name=g.contact.associated_person,
                                associated_designation=g.contact.designation,
                                associated_organisation=g.contact.associated_organisation,
                                association_category=contact_repository._RELATION_TO_CATEGORY.get(
                                    g.contact.relation_to_proposal, "Unknown Association"
                                ),
                                confidence_level=contact_repository._confidence_level(
                                    g.contact.confidence
                                ),
                                confidence_score=g.contact.confidence,
                                evidence_description="; ".join(g.decision.reasons),
                                evidence_text=g.contact.evidence_quote,
                                verification_status=g.decision.validity_status,
                                validity_status=g.decision.validity_status,
                                matched_identity_name=g.contact.matched_identity_name,
                                document_sub_section=g.decision.sub_section_id,
                                is_document_sealed=g.decision.is_document_sealed,
                                seal_page_number=g.decision.seal_page_number,
                                llm_model=g.contact.source_model,
                                llm_reasoning=g.contact.reasoning,
                            )
                            for g in gated
                        ],
                    )
                )

            if eff_settings.stop_when_mobile_and_email_found and await has_verified_mobile_and_email(
                sessions, proposal_id
            ):
                report.stopped_early_contacts_found = True
                break
            if eff_settings.stop_when_applicant_verified and any(
                g.decision.validity_status == "valid"
                and g.contact.relation_to_proposal in {"caf_applicant", "director_or_signatory"}
                for g in gated
            ):
                report.stopped_early_applicant_verified = True
                break
        except LLMBudgetExceededError:
            budget_stopped = True
            report.budget_exceeded_docs += 1
            async with sessions() as session, session.begin():
                await document_repository.update_page_checkpoints(
                    session, doc.id, llm_extraction_status="budget_exceeded",
                    error_message="Budget exceeded",
                )
        except LLMProcessingError as exc:
            has_doc_errors = True
            report.failed_docs += 1
            async with sessions() as session, session.begin():
                await document_repository.update_page_checkpoints(
                    session, doc.id, llm_extraction_status="failed",
                    error_message=type(exc).__name__,
                )
        except Exception as exc:
            # Never let a single unexpected DB/document error abort the remaining PDFs.
            has_doc_errors = True
            report.failed_docs += 1
            async with sessions() as session, session.begin():
                await document_repository.update_page_checkpoints(
                    session, doc.id, llm_extraction_status="failed",
                    error_message=f"{type(exc).__name__}: {exc}"[:500],
                )

    final_status = (
        "budget_exceeded"
        if budget_stopped
        else ("partial_error" if has_doc_errors else "completed")
    )
    if target_document_ids is None or budget_stopped:
        async with sessions() as session, session.begin():
            await proposal_repository.set_processing_status(
                session,
                proposal_id,
                final_status,
                error_message="LLM budget cap reached; raise cap and re-run to resume"
                if budget_stopped
                else None,
            )
    report.processing_status = final_status
    await _populate_report_metrics(sessions, report)
    return report


def format_analysis_report(report: ProposalAnalysisReport) -> str:
    """Render a PII-free post-analysis summary report."""
    lines = [
        f"=== ANALYSIS: Proposal #{report.proposal_id} "
        f"({report.proposal_number or 'N/A'} | {report.single_window_number or 'N/A'}) ===",
        f"Status: {report.processing_status}"
        + (" [stopped_early: valid mobile & email found]" if report.stopped_early_contacts_found else "")
        + (" [stopped_early: applicant verified]" if report.stopped_early_applicant_verified else ""),
        f"Documents: total={report.total_docs}, analyzed={report.analyzed_docs}, "
        f"skipped_analyzed={report.skipped_already_analyzed}, "
        f"cache_A+B={report.cache_hits_layer_a_and_b}, "
        f"cache_A_only={report.cache_hits_layer_a_only}, "
        f"budget_exceeded={report.budget_exceeded_docs}, "
        f"partial_error={report.partial_error_docs}, failed={report.failed_docs}, "
        f"non_pdf={report.skipped_non_pdf}, missing={report.missing_files}",
        f"Contacts: valid={report.validity_counts.get('valid', 0)}, "
        f"needs_review={report.validity_counts.get('needs_review', 0)}, "
        f"unverified_no_seal={report.validity_counts.get('unverified_no_seal', 0)}, "
        f"irrelevant={report.validity_counts.get('irrelevant', 0)}",
        f"Tokens: input={report.input_tokens} (cached={report.cached_input_tokens}), "
        f"output={report.output_tokens}",
        f"Cost: committed=${report.committed_cost_usd:.6f}, "
        f"uncertain=${report.uncertain_cost_usd:.6f}, "
        f"reserved=${report.reserved_cost_usd:.6f}, "
        f"effective=${report.effective_spend_usd:.6f} / ${report.budget_limit_usd:.2f} "
        f"(remaining=${report.remaining_budget_usd:.6f})",
    ]
    return "\n".join(lines)
