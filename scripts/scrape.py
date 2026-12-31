"""Command line scraper.

  python scripts/scrape.py search --sector INFRA-2 --year 2026 --max 5
  python scripts/scrape.py proposal "<proposal detail URL>"
  python scripts/scrape.py export
"""
import argparse
import asyncio
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.database.connection import SessionLocal, engine  # noqa: E402
from app.models import ExtractedContact, Proposal, ScrapingJob  # noqa: E402
from app.schemas.scraping import SearchFilters, StartScrapingRequest  # noqa: E402
from app.services import pipeline_service  # noqa: E402


def csv_safe(value):
    """Stop spreadsheet programs from running text taken from documents as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


async def export() -> None:
    path = get_settings().data_dir / "export" / "contacts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    async with SessionLocal() as session:
        rows = (await session.execute(select(Proposal, ExtractedContact).join(
            ExtractedContact, ExtractedContact.proposal_id == Proposal.id)
            .order_by(Proposal.id, ExtractedContact.normalised_value))).unique().all()
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["proposal_number", "single_window_number", "company", "contact_type", "contact", "category",
                         "confidence", "person", "designation", "document", "page", "reason", "evidence"])
        for proposal, c in rows:
            a = c.association
            writer.writerow([csv_safe(v) for v in (
                proposal.proposal_number, proposal.single_window_number, proposal.organisation_name, c.contact_type,
                c.normalised_value, a.association_category, a.confidence_level,
                a.associated_person_name, a.associated_designation, c.document.document_name,
                c.page_number, a.evidence_description, a.evidence_text)])
    print(f"{len(rows)} rows written to {path}")


async def run(args: argparse.Namespace) -> None:
    if args.command == "proposal":
        proposal_id = await pipeline_service.scrape_single(args.url, args.headless)
        print(f"Saved proposal with database id {proposal_id}")
    elif args.command == "search":
        values = {k: v for k, v in vars(args).items() if k in SearchFilters.model_fields and v}
        request = StartScrapingRequest(filters=SearchFilters(**values), max_proposals=args.max,
                                       refresh=args.refresh)
        job_id = await pipeline_service.create_job(request)
        print("\n>>> When the browser opens: type the CAPTCHA and click Search. <<<\n")
        await pipeline_service.run_search_job(job_id, request)
        async with SessionLocal() as session:
            job = await session.get(ScrapingJob, job_id)
        print(f"Job {job.job_status}: {job.processed_proposals} processed, "
              f"{job.failed_proposals} failed. {job.error_message or ''}")
    await export()
    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Advanced Search (you type the CAPTCHA)")
    for name in SearchFilters.model_fields:
        search.add_argument("--" + name.replace("_", "-"))
    search.add_argument("--max", type=int, default=5, help="0 = all results (default 5)")
    search.add_argument("--refresh", action="store_true")
    single = commands.add_parser("proposal", help="Scrape one proposal by URL")
    single.add_argument("url")
    single.add_argument("--headless", action="store_true")
    commands.add_parser("export", help="Write data/export/contacts.csv")
    setup_logging()
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
