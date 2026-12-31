from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import DocumentSealVerification, ProposalDocument
from app.services.seal_verification_service import PageSealRecord


def _clip(value: str | None, max_len: int) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return text[:max_len] if len(text) > max_len else text


async def get_or_create(session: AsyncSession, proposal_id: int, section: str, document_name: str,
                        file_name: str) -> ProposalDocument:
    row = (await session.scalars(select(ProposalDocument).where(
        ProposalDocument.proposal_id == proposal_id, ProposalDocument.section == section,
        ProposalDocument.document_name == document_name,
        ProposalDocument.file_name == file_name))).first()
    if row is None:
        row = ProposalDocument(proposal_id=proposal_id, section=section,
                               document_name=document_name, file_name=file_name)
        session.add(row)
        await session.flush()
    return row


async def list_for_proposal(session: AsyncSession, proposal_id: int) -> list[ProposalDocument]:
    return list(await session.scalars(select(ProposalDocument).where(
        ProposalDocument.proposal_id == proposal_id).order_by(ProposalDocument.id)))


async def update_triage_and_cache_meta(
    session: AsyncSession,
    document_id: int,
    *,
    file_sha256: str,
    document_tier: int,
    has_pdf_sig_field: bool,
    extraction_version: str | None = None,
    prompt_version: str | None = None,
    schema_version: str | None = None,
    cache_source_document_id: int | None = None,
    cached_identity_profile_hash: str | None = None,
) -> None:
    doc = await session.get(ProposalDocument, document_id)
    if doc is None:
        raise ValueError(f"Document {document_id} not found")
    doc.file_sha256 = file_sha256
    doc.document_tier = document_tier
    doc.has_pdf_sig_field = has_pdf_sig_field
    if extraction_version is not None:
        doc.extraction_version = extraction_version
    if prompt_version is not None:
        doc.prompt_version = prompt_version
    if schema_version is not None:
        doc.schema_version = schema_version
    doc.cache_source_document_id = cache_source_document_id
    doc.cached_identity_profile_hash = cached_identity_profile_hash
    await session.flush()


async def update_page_checkpoints(
    session: AsyncSession,
    document_id: int,
    *,
    llm_extraction_status: str,
    completed_pages: Sequence[int] | None = None,
    pending_pages: Sequence[int] | None = None,
    seal_completed_pages: Sequence[int] | None = None,
    seal_pending_pages: Sequence[int] | None = None,
    error_message: str | None = None,
) -> None:
    doc = await session.get(ProposalDocument, document_id)
    if doc is None:
        raise ValueError(f"Document {document_id} not found")
    doc.llm_extraction_status = llm_extraction_status
    if completed_pages is not None:
        doc.completed_pages = list(completed_pages)
    if pending_pages is not None:
        doc.pending_pages = list(pending_pages)
    if seal_completed_pages is not None:
        doc.seal_completed_pages = list(seal_completed_pages)
    if seal_pending_pages is not None:
        doc.seal_pending_pages = list(seal_pending_pages)
    if error_message is not None:
        doc.error_message = error_message
    await session.flush()


async def replace_seal_verifications(
    session: AsyncSession,
    document_id: int,
    records: Sequence[PageSealRecord],
    *,
    summary_record: PageSealRecord | None = None,
) -> None:
    """Replace per-page seal verification rows and update document-level summary columns."""
    doc = await session.get(ProposalDocument, document_id)
    if doc is None:
        raise ValueError(f"Document {document_id} not found")
    await session.execute(
        delete(DocumentSealVerification).where(
            DocumentSealVerification.document_id == document_id
        )
    )
    for rec in records:
        r = rec.result
        session.add(
            DocumentSealVerification(
                document_id=document_id,
                page_number=rec.page_number,
                sub_section_id=_clip(rec.sub_section_id, 60),
                has_company_seal=r.has_company_seal,
                has_government_seal=r.has_government_seal,
                has_handwritten_signature=r.has_handwritten_signature,
                has_digital_signature=r.has_digital_signature,
                has_pdf_sig_field_hint=rec.has_pdf_sig_field_hint,
                seal_text=r.seal_text,
                seal_matches_company=r.seal_matches_company,
                org_match_verified=rec.org_match_verified,
                matched_organisation=_clip(rec.matched_organisation, 500),
                signatory_name=_clip(r.signatory_name, 300),
                signatory_designation=_clip(r.signatory_designation, 200),
                signed_date=_clip(r.signed_date, 40),
                confidence=r.confidence,
                visual_evidence=r.visual_evidence,
                disclaimer=rec.disclaimer,
                llm_model=_clip(rec.source_model, 80),
            )
        )
    if summary_record is not None:
        sr = summary_record.result
        doc.has_company_seal = sr.has_company_seal
        doc.has_government_seal = sr.has_government_seal
        doc.has_handwritten_signature = sr.has_handwritten_signature
        doc.has_digital_signature = sr.has_digital_signature
        doc.has_pdf_sig_field = summary_record.has_pdf_sig_field_hint
        doc.seal_page_number = summary_record.page_number
        doc.seal_text = sr.seal_text
        doc.seal_matches_company = summary_record.org_match_verified or sr.seal_matches_company
        doc.seal_signatory_name = _clip(sr.signatory_name, 300)
        doc.seal_signatory_designation = _clip(sr.signatory_designation, 200)
        doc.seal_signed_date = _clip(sr.signed_date, 40)
        doc.seal_confidence = sr.confidence
        doc.seal_evidence = sr.visual_evidence
    await session.flush()


async def list_seal_verifications(
    session: AsyncSession, document_id: int
) -> list[DocumentSealVerification]:
    return list(
        await session.scalars(
            select(DocumentSealVerification)
            .where(DocumentSealVerification.document_id == document_id)
            .order_by(DocumentSealVerification.page_number)
        )
    )
