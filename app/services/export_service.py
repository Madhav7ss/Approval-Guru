"""Reusable CSV export helper shared by CLI (`scripts/scrape.py`) and API scraping jobs."""
import csv
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.database.connection import SessionLocal
from app.models import ExtractedContact, Proposal


def csv_safe(value):
    """Stop spreadsheet programs from running text taken from documents as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


async def export_contacts_csv(
    *,
    sessions: async_sessionmaker[AsyncSession] = SessionLocal,
    export_dir: Path | None = None,
) -> tuple[int, Path]:
    """Write data/export/contacts.csv from PostgreSQL and return (row_count, path)."""
    base_dir = export_dir if export_dir is not None else get_settings().data_dir / "export"
    path = base_dir / "contacts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    async with sessions() as session:
        rows = (
            await session.execute(
                select(Proposal, ExtractedContact)
                .join(ExtractedContact, ExtractedContact.proposal_id == Proposal.id)
                .order_by(Proposal.id, ExtractedContact.normalised_value)
            )
        ).unique().all()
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
    return len(rows), path
