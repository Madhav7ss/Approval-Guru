"""Command line scraper.

  python scripts/scrape.py search --sector INFRA-2 --year 2026 --max 5
  python scripts/scrape.py proposal "<proposal detail URL>"
  python scripts/scrape.py analyze --proposal-id 2 --dry-run
  python scripts/scrape.py analyze --all --export
  python scripts/scrape.py export
"""
import argparse
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.database.connection import SessionLocal, engine  # noqa: E402
from app.models import ScrapingJob  # noqa: E402
from app.schemas.scraping import SearchFilters, StartScrapingRequest  # noqa: E402
from app.services import export_service, offline_analysis_service, pipeline_service  # noqa: E402
from app.services.export_service import (  # noqa: E402,F401
    VALID_CONTACTS_HEADERS,
    csv_safe,
    write_valid_contacts_csv,
)


async def export(
    *,
    sessions=SessionLocal,
    export_dir: Path | None = None,
    validity_status: str | None = None,
    sealed_only: bool = False,
) -> tuple[int, int]:
    """Write contacts.csv (backward-compatible) and valid_contacts.csv (valid only)."""
    base_dir = export_dir if export_dir is not None else get_settings().data_dir / "export"
    total_count, valid_count = await export_service.export_csvs(
        sessions=sessions,
        export_dir=base_dir,
        validity_status=validity_status,
        sealed_only=sealed_only,
    )
    print(f"{total_count} rows written to {base_dir / 'contacts.csv'}")
    print(f"{valid_count} valid rows written to {base_dir / 'valid_contacts.csv'}")
    return total_count, valid_count


async def run_analyze(
    args: argparse.Namespace,
    *,
    sessions=SessionLocal,
    settings=None,
) -> None:
    """Execute offline `analyze` CLI command (dry-run works on revision 0002 without API key)."""
    active_settings = settings if settings is not None else get_settings()
    if args.max_budget is not None and (not math.isfinite(args.max_budget) or args.max_budget <= 0):
        raise ValueError("--max-budget must be a finite positive number")

    if args.all:
        proposal_ids = await offline_analysis_service.list_proposal_ids(sessions)
        if not proposal_ids:
            print("No proposals found in database.")
            return
    else:
        proposal_ids = [args.proposal_id]

    if args.dry_run:
        if args.export:
            print("Note: --export is skipped during --dry-run (dry-run is strictly read-only).")
        for pid in proposal_ids:
            report = await offline_analysis_service.dry_run_proposal(
                sessions, pid, settings=active_settings, max_budget_usd=args.max_budget
            )
            print(offline_analysis_service.format_dry_run_report(report))
            print()
        return

    if not active_settings.openai_api_key.strip():
        raise ValueError("OPENAI_API_KEY must be set in .env before running live analyze")

    for pid in proposal_ids:
        report = await offline_analysis_service.analyze_proposal(
            sessions,
            pid,
            settings=active_settings,
            refresh=args.refresh,
            max_budget_usd=args.max_budget,
        )
        print(offline_analysis_service.format_analysis_report(report))
        print()

    if args.export:
        await export(sessions=sessions)


async def run(args: argparse.Namespace) -> None:
    if args.command == "analyze":
        await run_analyze(args)
        await engine.dispose()
        return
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Advanced Search (you type the CAPTCHA)")
    for name in SearchFilters.model_fields:
        search.add_argument("--" + name.replace("_", "-"))
    search.add_argument("--max", type=int, default=0, help="0 = all results (default 0 = all)")
    search.add_argument("--refresh", action="store_true")
    single = commands.add_parser("proposal", help="Scrape one proposal by URL")
    single.add_argument("url")
    single.add_argument("--headless", action="store_true")
    analyze = commands.add_parser(
        "analyze", help="Analyze already-downloaded proposal PDFs offline (no browser scraping)"
    )
    target = analyze.add_mutually_exclusive_group(required=True)
    target.add_argument("--proposal-id", type=int, help="Analyze one proposal by database id")
    target.add_argument("--all", action="store_true", help="Analyze all proposals in database")
    analyze.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only triage and upper-bound cost estimate (no API key, no DB writes)",
    )
    analyze.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore saved identity profile, checkpoints, and caches",
    )
    analyze.add_argument(
        "--max-budget",
        type=float,
        default=None,
        help="Override MAX_LLM_COST_PER_PROPOSAL_USD for this run",
    )
    analyze.add_argument(
        "--export",
        action="store_true",
        help="Write data/export/contacts.csv and valid_contacts.csv after analysis",
    )
    commands.add_parser("export", help="Write data/export/contacts.csv")
    return parser


def main() -> None:
    parser = build_parser()
    setup_logging()
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
