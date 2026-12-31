"""Command line scraper.

  python scripts/scrape.py search --sector INFRA-2 --year 2026 --max 5
  python scripts/scrape.py proposal "<proposal detail URL>"
  python scripts/scrape.py export
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.logging import setup_logging  # noqa: E402
from app.database.connection import SessionLocal, engine  # noqa: E402
from app.models import ScrapingJob  # noqa: E402
from app.schemas.scraping import SearchFilters, StartScrapingRequest  # noqa: E402
from app.services import export_service, pipeline_service  # noqa: E402
from app.services.export_service import csv_safe  # noqa: E402,F401


async def export() -> None:
    count, path = await export_service.export_contacts_csv(sessions=SessionLocal)
    print(f"{count} rows written to {path}")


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
