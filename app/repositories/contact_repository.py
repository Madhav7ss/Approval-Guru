from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ContactAssociation, ExtractedContact, Proposal
from app.services.contact_association_service import Association
from app.services.contact_extraction_service import FoundContact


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


async def search(session: AsyncSession, proposal_id: int | None = None, mobile: str | None = None,
                 email: str | None = None, company: str | None = None, category: str | None = None,
                 limit: int = 100, offset: int = 0) -> list[ExtractedContact]:
    query = select(ExtractedContact).order_by(ExtractedContact.id)
    if proposal_id is not None:
        query = query.where(ExtractedContact.proposal_id == proposal_id)
    if mobile:
        query = query.where(ExtractedContact.contact_type == "mobile",
                            ExtractedContact.normalised_value.endswith(mobile[-10:]))
    if email:
        query = query.where(ExtractedContact.normalised_value == email.lower())
    if category:
        query = query.join(ContactAssociation).where(ContactAssociation.association_category == category)
    if company:
        query = query.join(Proposal, Proposal.id == ExtractedContact.proposal_id).where(
            or_(Proposal.organisation_name.ilike(f"%{company}%")))
    return list((await session.scalars(query.limit(limit).offset(offset))).unique())


async def get(session: AsyncSession, contact_id: int) -> ExtractedContact | None:
    return await session.get(ExtractedContact, contact_id)
