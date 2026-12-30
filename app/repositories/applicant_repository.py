from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Applicant


async def get_for_proposal(session: AsyncSession, proposal_id: int) -> Applicant | None:
    return (await session.scalars(select(Applicant).where(Applicant.proposal_id == proposal_id))).first()


async def upsert(session: AsyncSession, proposal_id: int, data: dict) -> None:
    row = await get_for_proposal(session, proposal_id)
    if row is None:
        row = Applicant(proposal_id=proposal_id)
        session.add(row)
    for key, value in data.items():
        setattr(row, key, value)
