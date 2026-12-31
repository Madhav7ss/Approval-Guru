from collections.abc import Sequence

from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ContactAssociation, ExtractedContact, Proposal
from app.services.contact_association_service import Association
from app.services.contact_extraction_service import FoundContact
from app.services.validity_gate_service import GatedContact

_RELATION_TO_CATEGORY = {
    "caf_applicant": "Applicant Contact",
    "director_or_signatory": "Applicant Contact",
    "co_applicant_entity": "Company Contact",
    "company_general": "Company Contact",
    "project_staff": "Project Contact",
    "consultant": "Environmental Consultant Contact",
    "government_officer": "Other Named Person",
    "third_party": "Other Named Person",
    "unknown": "Unknown Association",
}


def _confidence_level(score: float) -> str:
    if score >= 0.85:
        return "High"
    if score >= 0.55:
        return "Medium"
    return "Low"


async def replace_for_document(session: AsyncSession, proposal_id: int, document_id: int,
                               items: list[tuple[FoundContact, Association]]) -> None:
    """Re-processing a document replaces its own rows; other documents' evidence is kept."""
    old = select(ExtractedContact.id).where(ExtractedContact.document_id == document_id)
    await session.execute(delete(ContactAssociation).where(
        ContactAssociation.extracted_contact_id.in_(old)))
    await session.execute(delete(ExtractedContact).where(ExtractedContact.document_id == document_id))
    for found, link in items:
        session.add(ExtractedContact(
            proposal_id=proposal_id, document_id=document_id, contact_value=found.value,
            normalised_value=found.normalised, contact_type=found.contact_type,
            page_number=found.page_number, char_start=found.start, char_end=found.end,
            surrounding_text=found.surrounding, extraction_method=found.method,
            association=ContactAssociation(
                associated_person_name=link.person, associated_designation=link.designation,
                associated_organisation=link.organisation, association_category=link.category,
                confidence_level=link.level, confidence_score=link.score,
                evidence_description=link.description, evidence_text=link.evidence,
                verification_status=link.verification)))


async def replace_gated_for_document(
    session: AsyncSession,
    proposal_id: int,
    document_id: int,
    items: Sequence[GatedContact],
) -> None:
    """Atomically replace a document's LLM-extracted contacts & validity decisions."""
    old = select(ExtractedContact.id).where(ExtractedContact.document_id == document_id)
    await session.execute(
        delete(ContactAssociation).where(ContactAssociation.extracted_contact_id.in_(old))
    )
    await session.execute(
        delete(ExtractedContact).where(ExtractedContact.document_id == document_id)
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
                    association_category=_RELATION_TO_CATEGORY.get(
                        c.relation_to_proposal, "Unknown Association"
                    ),
                    confidence_level=_confidence_level(c.confidence),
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


async def search(
    session: AsyncSession,
    proposal_id: int | None = None,
    mobile: str | None = None,
    email: str | None = None,
    company: str | None = None,
    category: str | None = None,
    validity_status: str | None = None,
    sealed_only: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> list[ExtractedContact]:
    query = select(ExtractedContact).order_by(ExtractedContact.id)
    if proposal_id is not None:
        query = query.where(ExtractedContact.proposal_id == proposal_id)
    if mobile:
        query = query.where(
            ExtractedContact.contact_type == "mobile",
            ExtractedContact.normalised_value.endswith(mobile[-10:]),
        )
    if email:
        query = query.where(ExtractedContact.normalised_value == email.lower())
    needs_assoc_join = bool(category or validity_status or sealed_only)
    if needs_assoc_join:
        query = query.join(ContactAssociation)
        if category:
            query = query.where(ContactAssociation.association_category == category)
        if validity_status:
            query = query.where(ContactAssociation.validity_status == validity_status)
        if sealed_only:
            query = query.where(ContactAssociation.is_document_sealed.is_(True))
    if company:
        query = query.join(Proposal, Proposal.id == ExtractedContact.proposal_id).where(
            or_(Proposal.organisation_name.ilike(f"%{company}%"))
        )
    return list((await session.scalars(query.limit(limit).offset(offset))).unique())


async def get(session: AsyncSession, contact_id: int) -> ExtractedContact | None:
    return await session.get(ExtractedContact, contact_id)
