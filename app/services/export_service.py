"""Reusable CSV export helper (contacts.csv + valid-only valid_contacts.csv).

Shared by both the CLI (`scripts/scrape.py`) and API scraping jobs (`pipeline_service.py`).
Prevents spreadsheet formula injection and never exports CAF default phone values.
"""
from __future__ import annotations

import csv
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.database.connection import SessionLocal
from app.models import ContactAssociation, ExtractedContact, Proposal

VALID_CONTACTS_HEADERS = [
    "proposal_id",
    "proposal_number",
    "single_window_number",
    "document_name",
    "contact_value",
    "contact_type",
    "associated_person",
    "associated_organisation",
    "relation_to_proposal",
    "validity_status",
    "evidence_page_number",
    "evidence_text",
    "evidence_description",
    "evidence_verified",
    "is_document_sealed",
    "seal_page_number",
    "document_sub_section",
    "decision_reasons",
]


def csv_safe(value):
    """Stop spreadsheet programs from running text taken from documents as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


async def write_valid_contacts_csv(
    path: Path,
    sessions: async_sessionmaker[AsyncSession] = SessionLocal,
    *,
    validity_status: str | None = "valid",
    sealed_only: bool = False,
) -> int:
    """Export verified contacts (default: validity_status='valid') without CAF phone values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stmt = (
        select(Proposal, ExtractedContact)
        .join(ExtractedContact, ExtractedContact.proposal_id == Proposal.id)
        .join(ContactAssociation, ContactAssociation.extracted_contact_id == ExtractedContact.id)
        .order_by(Proposal.id, ExtractedContact.normalised_value)
    )
    if validity_status is not None:
        stmt = stmt.where(ContactAssociation.validity_status == validity_status)
    if sealed_only:
        stmt = stmt.where(ContactAssociation.is_document_sealed.is_(True))
    async with sessions() as session:
        rows = (await session.execute(stmt)).unique().all()
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(VALID_CONTACTS_HEADERS)
        for proposal, c in rows:
            a = c.association
            reasons = "; ".join(a.decision_reasons) if a.decision_reasons else ""
            writer.writerow([
                csv_safe(v)
                for v in (
                    proposal.id,
                    proposal.proposal_number,
                    proposal.single_window_number,
                    c.document.document_name,
                    c.normalised_value,
                    c.contact_type,
                    a.associated_person_name,
                    a.associated_organisation or proposal.organisation_name,
                    a.relation_to_proposal,
                    a.validity_status,
                    c.page_number,
                    a.evidence_text,
                    a.evidence_description,
                    c.evidence_verified,
                    a.is_document_sealed,
                    a.seal_page_number,
                    a.document_sub_section or c.document_sub_section,
                    reasons,
                )
            ])
    return len(rows)


async def export_csvs(
    *,
    sessions: async_sessionmaker[AsyncSession] = SessionLocal,
    export_dir: Path | None = None,
    validity_status: str | None = None,
    sealed_only: bool = False,
) -> tuple[int, int]:
    """Write contacts.csv (backward-compatible) and valid_contacts.csv (valid only)."""
    base_dir = export_dir if export_dir is not None else get_settings().data_dir / "export"
    path = base_dir / "contacts.csv"
    valid_path = base_dir / "valid_contacts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    stmt = (
        select(Proposal, ExtractedContact)
        .join(ExtractedContact, ExtractedContact.proposal_id == Proposal.id)
        .join(ContactAssociation, ContactAssociation.extracted_contact_id == ExtractedContact.id)
        .order_by(Proposal.id, ExtractedContact.normalised_value)
    )
    if validity_status is not None:
        stmt = stmt.where(ContactAssociation.validity_status == validity_status)
    if sealed_only:
        stmt = stmt.where(ContactAssociation.is_document_sealed.is_(True))
    async with sessions() as session:
        rows = (await session.execute(stmt)).unique().all()
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "proposal_number", "single_window_number", "company", "contact_type", "contact",
            "category", "confidence", "person", "designation", "document", "page", "reason",
            "evidence",
        ])
        for proposal, c in rows:
            a = c.association
            writer.writerow([
                csv_safe(v)
                for v in (
                    proposal.proposal_number, proposal.single_window_number,
                    proposal.organisation_name, c.contact_type, c.normalised_value,
                    a.association_category, a.confidence_level, a.associated_person_name,
                    a.associated_designation, c.document.document_name, c.page_number,
                    a.evidence_description, a.evidence_text,
                )
            ])
    valid_count = await write_valid_contacts_csv(
        valid_path, sessions=sessions, validity_status="valid", sealed_only=sealed_only
    )
    return len(rows), valid_count
