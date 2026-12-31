from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_session
from app.repositories import contact_repository
from app.schemas.contact import ContactOut

ValidityFilter = Literal["valid", "needs_review", "unverified_no_seal", "irrelevant"]

router = APIRouter(prefix="/api/contacts", tags=["contacts"])


@router.get("", response_model=list[ContactOut])
async def search_contacts(mobile: str | None = Query(None, pattern=r"^\+?\d{10,14}$"),
                          email: str | None = None, company: str | None = None,
                          category: str | None = None,
                          validity_status: ValidityFilter | None = None,
                          sealed_only: bool = False,
                          limit: int = Query(100, ge=1, le=500),
                          offset: int = Query(0, ge=0), session: AsyncSession = Depends(get_session)):
    return await contact_repository.search(session, mobile=mobile, email=email, company=company,
                                           category=category, validity_status=validity_status,
                                           sealed_only=sealed_only, limit=limit, offset=offset)


@router.get("/{contact_id}", response_model=ContactOut)
async def get_contact(contact_id: int, session: AsyncSession = Depends(get_session)):
    contact = await contact_repository.get(session, contact_id)
    if contact is None:
        raise HTTPException(404, "Contact not found")
    return contact
