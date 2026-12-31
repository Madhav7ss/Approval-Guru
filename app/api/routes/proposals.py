from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_session
from app.repositories import (applicant_repository, contact_repository, document_repository,
                              proposal_repository)
from app.schemas.applicant import ApplicantOut
from app.schemas.contact import ContactOut
from app.schemas.document import DocumentOut
from app.schemas.proposal import ProposalDetail, ProposalOut

ValidityFilter = Literal["valid", "needs_review", "unverified_no_seal", "irrelevant"]

router = APIRouter(prefix="/api/proposals", tags=["proposals"])


async def _proposal(proposal_id: int, session: AsyncSession = Depends(get_session)):
    proposal = await proposal_repository.get_full(session, proposal_id)
    if proposal is None:
        raise HTTPException(404, "Proposal not found")
    return proposal


@router.get("", response_model=list[ProposalOut])
async def list_proposals(state: str | None = None, district: str | None = None,
                         sector: str | None = None, proposal_status: str | None = None,
                         organisation: str | None = None, limit: int = Query(50, ge=1, le=200),
                         offset: int = Query(0, ge=0), session: AsyncSession = Depends(get_session)):
    filters = {"state": state, "district": district, "sector": sector,
               "proposal_status": proposal_status, "organisation": organisation}
    return await proposal_repository.list_proposals(session, filters, limit, offset)


@router.get("/{proposal_id}", response_model=ProposalDetail)
async def get_proposal(proposal=Depends(_proposal)):
    return proposal


@router.get("/{proposal_id}/applicant", response_model=ApplicantOut)
async def get_applicant(proposal_id: int, session: AsyncSession = Depends(get_session)):
    applicant = await applicant_repository.get_for_proposal(session, proposal_id)
    if applicant is None:
        raise HTTPException(404, "Applicant not found")
    return applicant


@router.get("/{proposal_id}/documents", response_model=list[DocumentOut])
async def get_documents(proposal_id: int, session: AsyncSession = Depends(get_session)):
    return await document_repository.list_for_proposal(session, proposal_id)


@router.get("/{proposal_id}/contacts", response_model=list[ContactOut])
async def get_contacts(proposal_id: int,
                       validity_status: ValidityFilter | None = None,
                       sealed_only: bool = False,
                       limit: int = Query(500, ge=1, le=2000),
                       session: AsyncSession = Depends(get_session)):
    return await contact_repository.search(
        session,
        proposal_id=proposal_id,
        validity_status=validity_status,
        sealed_only=sealed_only,
        limit=limit,
    )
