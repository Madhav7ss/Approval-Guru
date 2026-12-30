from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ProposalDocument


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
