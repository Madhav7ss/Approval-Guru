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


async def save_identity_profile(
    session: AsyncSession,
    proposal_id: int,
    *,
    profile: dict,
    profile_hash: str,
    allowlisted_text: str | None = None,
) -> None:
    """Persist allowlisted non-phone ProposalIdentityProfile JSON and its SHA-256 hash."""
    proposal = await session.get(Proposal, proposal_id)
    if proposal is None:
        raise ValueError(f"Proposal {proposal_id} not found")
    proposal.identity_profile = profile
    proposal.identity_profile_hash = profile_hash
    if allowlisted_text is not None:
        proposal.raw_caf_text = allowlisted_text
    await session.flush()


async def get_identity_profile(
    session: AsyncSession, proposal_id: int
) -> tuple[dict | None, str | None]:
    proposal = await session.get(Proposal, proposal_id)
    if proposal is None:
        return None, None
    return proposal.identity_profile, proposal.identity_profile_hash


async def set_processing_status(
    session: AsyncSession,
    proposal_id: int,
    status: str,
    *,
    error_message: str | None = None,
) -> None:
    proposal = await session.get(Proposal, proposal_id)
    if proposal is None:
        raise ValueError(f"Proposal {proposal_id} not found")
    proposal.processing_status = status
    proposal.error_message = error_message
    await session.flush()
