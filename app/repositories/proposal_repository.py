from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import Organisation, Proposal


async def find(session: AsyncSession, portal_id: str | None = None,
               number: str | None = None) -> Proposal | None:
    conditions = []
    if portal_id:
        conditions.append(Proposal.portal_proposal_id == portal_id)
    if number:
        conditions.append(Proposal.proposal_number == number)
    if not conditions:
        return None
    return (await session.scalars(select(Proposal).where(or_(*conditions)).limit(1))).first()


async def upsert(session: AsyncSession, portal_id: str, data: dict) -> Proposal:
    proposal = await find(session, portal_id, data.get("proposal_number"))
    if proposal is None:
        proposal = Proposal(portal_proposal_id=portal_id)
        session.add(proposal)
    for key, value in data.items():
        if value is not None:
            setattr(proposal, key, value)
    await session.flush()
    return proposal


async def upsert_organisation(session: AsyncSession, proposal_id: int, data: dict) -> None:
    row = (await session.scalars(select(Organisation).where(
        Organisation.proposal_id == proposal_id))).first()
    if row is None:
        row = Organisation(proposal_id=proposal_id)
        session.add(row)
    for key, value in data.items():
        setattr(row, key, value)


async def list_proposals(session: AsyncSession, filters: dict, limit: int, offset: int) -> list[Proposal]:
    query = select(Proposal).order_by(Proposal.id)
    for column in ("state", "district", "sector", "proposal_status"):
        if filters.get(column):
            query = query.where(getattr(Proposal, column).ilike(filters[column]))
    if filters.get("organisation"):
        query = query.where(Proposal.organisation_name.ilike(f"%{filters['organisation']}%"))
    return list(await session.scalars(query.limit(limit).offset(offset)))


async def get_full(session: AsyncSession, proposal_id: int) -> Proposal | None:
    return await session.get(Proposal, proposal_id, options=[
        selectinload(Proposal.applicant), selectinload(Proposal.organisation),
        selectinload(Proposal.documents)])
