"""Orchestrates one proposal end to end, and a whole search job."""
import asyncio
import logging
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

from playwright.async_api import Page
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.exceptions import DocumentRetrievalError
from app.database.connection import SessionLocal
from app.models import ScrapingJob
from app.repositories import (applicant_repository, contact_repository, document_repository,
                              proposal_repository)
from app.schemas.scraping import StartScrapingRequest
from app.services import (caf_extraction_service, export_service, part_b_extraction_service,
                          pdf_preview_service, proposal_service, search_service)
from app.services.contact_association_service import CafIdentity, associate
from app.services.contact_extraction_service import extract_contacts
from app.services.image_ocr_service import image_to_text
from app.services.pdf_extraction_service import extract_pdf
from app.services.portal_browser_service import PortalBrowser, settle
from app.utils.image_files import save_data_uri

log = logging.getLogger(__name__)
Sessions = async_sessionmaker[AsyncSession]

PRIORITY_LETTER_KEYWORDS = ("undertaking", "declaration", "covering letter", "cover letter")


def is_priority_letter(entry: part_b_extraction_service.DocumentEntry) -> bool:
    """True for Undertaking, Declaration, or Covering Letter PDFs (for any proposal)."""
    if entry.document_type != "pdf":
        return False
    combined = f"{entry.document_name or ''} {entry.file_name or ''} {entry.description or ''}".lower()
    return any(keyword in combined for keyword in PRIORITY_LETTER_KEYWORDS)


def portal_id_from_url(url: str) -> str:
    """detail page: ?proposal=<id>   report page: ?proposalId=<id>"""
    fragment = urlsplit(url).fragment
    query = parse_qs(fragment.partition("?")[2] or urlsplit(url).query)
    for key in ("proposal", "proposalId"):
        value = query.get(key, [""])[0]
        if value.isdigit():
            return value
    raise ValueError(f"No numeric proposal id in URL: {url}")


def identity_from(caf: caf_extraction_service.CafData) -> CafIdentity:
    a, o = caf.applicant, caf.organisation
    return CafIdentity(a["applicant_name"], a["designation"], a["email"], a["mobile_number"],
                       o["organisation_name"], o["email"], o["mobile_number"])


async def process_proposal(browser: PortalBrowser, page: Page, sessions: Sessions,
                           listed: dict | None = None) -> int:
    """`page` shows a proposal detail page (or the report page). Returns the DB id."""
    await settle(page, 2000)
    detail_url = page.url
    portal_id = portal_id_from_url(detail_url)
    if "/report/" not in page.url:
        page = await caf_extraction_service.open_view_proposal(page)
    caf = await caf_extraction_service.extract_caf(page)

    async with sessions() as session, session.begin():
        data = {**(listed or {}), **caf.proposal,
                "organisation_name": caf.organisation["organisation_name"],
                "detail_url": detail_url, "processing_status": "processing", "error_message": None}
        proposal = await proposal_repository.upsert(session, portal_id, data)
        await proposal_repository.upsert_organisation(session, proposal.id, caf.organisation)
        await applicant_repository.upsert(session, proposal.id, caf.applicant)
        proposal_id = proposal.id

    identity = identity_from(caf)
    folder = get_settings().data_dir / "documents" / portal_id
    failures = 0

    async def _process_entry(entry: part_b_extraction_service.DocumentEntry) -> bool:
        """Process one Part B document. Returns True if at least one mobile number was found."""
        nonlocal failures
        async with sessions() as session, session.begin():
            document = await document_repository.get_or_create(
                session, proposal_id, entry.section, entry.document_name, entry.file_name)
            document.document_type, document.description = entry.document_type, entry.description
            if document.extraction_status == "extracted":
                return False
            document_id = document.id
            if entry.document_type != "pdf":
                document.extraction_status = "skipped_not_pdf"
                return False

        status, error, pages, source_url, path = "extracted", None, None, None, None
        contacts = []
        try:
            path, source_url = await pdf_preview_service.process_document_preview(
                page, entry, folder / str(document_id))
            text = await asyncio.to_thread(extract_pdf, path)
            pages = text.page_count
            contacts = [(c, associate(c, identity)) for c in extract_contacts(text.pages)]
            if text.pages_needing_ocr:
                status = "needs_ocr"
                error = f"{text.pages_needing_ocr} scanned page(s) not read (check Tesseract)"
            log.info("Document %s: %s pages, %s contacts", document_id, pages, len(contacts))
        except DocumentRetrievalError as exc:
            status, error = "retrieval_failed", str(exc)
        except Exception as exc:
            log.exception("Document %s could not be processed", document_id)
            status, error = "extraction_failed", f"{type(exc).__name__}: {exc}"[:500]
        failures += status.endswith("failed")

        async with sessions() as session, session.begin():
            document = await document_repository.get_or_create(
                session, proposal_id, entry.section, entry.document_name, entry.file_name)
            document.extraction_status, document.error_message = status, error
            document.page_count = pages
            document.preview_url = document.document_url = source_url
            document.file_path = str(path) if path else None
            await contact_repository.replace_for_document(session, proposal_id, document.id, contacts)
        await page.wait_for_timeout(int(get_settings().request_delay_seconds * 1000))
        return any(c.contact_type == "mobile" for c, _ in contacts)

    all_entries = await part_b_extraction_service.discover_documents(page)
    priority_entries = [entry for entry in all_entries if is_priority_letter(entry)]
    other_entries = [entry for entry in all_entries if not is_priority_letter(entry)]

    found_mobile_in_priority = False
    if priority_entries:
        log.info("Checking %s priority letter(s) first (Undertaking / Declaration / Covering Letter)",
                 len(priority_entries))
        for entry in priority_entries:
            if await _process_entry(entry):
                found_mobile_in_priority = True

    if found_mobile_in_priority:
        log.info("Proposal %s: mobile number found in priority letter(s); skipping %s other document(s)",
                 proposal_id, len(other_entries))
    else:
        if priority_entries:
            log.info("Proposal %s: no mobile number found in priority letter(s); checking %s other document(s)",
                     proposal_id, len(other_entries))
        for entry in other_entries:
            await _process_entry(entry)

    async with sessions() as session, session.begin():
        proposal = await proposal_repository.find(session, portal_id)
        proposal.processing_status = "completed_with_errors" if failures else "completed"
    return proposal_id


async def scrape_single(url: str, headless: bool | None = None, sessions: Sessions = SessionLocal) -> int:
    """One known proposal URL (no search, so no CAPTCHA)."""
    async with PortalBrowser(headless) as browser:
        await browser.goto(browser.page, url)
        return await process_proposal(browser, browser.page, sessions)


async def _update_job(sessions: Sessions, job_id: int, **values) -> None:
    async with sessions() as session, session.begin():
        job = await session.get(ScrapingJob, job_id)
        for key, value in values.items():
            setattr(job, key, value)


async def create_job(request: StartScrapingRequest, sessions: Sessions = SessionLocal) -> int:
    async with sessions() as session, session.begin():
        job = ScrapingJob(search_configuration=request.model_dump(mode="json"),
                          started_at=datetime.now(UTC))
        session.add(job)
    return job.id


async def run_search_job(job_id: int, request: StartScrapingRequest,
                         resume: asyncio.Event | None = None, sessions: Sessions = SessionLocal) -> None:
    processed = failed = 0
    try:
        async with PortalBrowser(headless=False) as browser:  # the user must see the CAPTCHA
            page = await search_service.open_advanced_search(browser)
            await search_service.apply_filters(page, request.filters)
            await search_service.handle_captcha(page)
            if not await search_service.wait_for_results(page, resume):
                await _update_job(sessions, job_id, job_status="completed",
                                  completed_at=datetime.now(UTC))
                log.info("The search returned no results")
                return
            total = await proposal_service.total_results(page)
            target = min(total, request.max_proposals) if request.max_proposals else total
            await _update_job(sessions, job_id, job_status="running", total_proposals=target)
            log.info("%s results, processing %s", total, target)
            if target > 10:
                await proposal_service.set_page_size(page)

            seen: set[str] = set()
            async for listed, link in proposal_service.iter_result_rows(page):
                number = listed["proposal_number"]
                if processed + failed >= target:
                    break
                if number in seen:
                    continue
                seen.add(number)
                async with sessions() as session:
                    existing = await proposal_repository.find(session, number=number)
                if existing and existing.processing_status == "completed" and not request.refresh:
                    processed += 1
                else:
                    detail = None
                    try:
                        async with page.context.expect_page() as popup:
                            await link.click()  # the portal opens the proposal in a new tab
                        detail = await popup.value
                        await process_proposal(browser, detail, sessions, listed)
                        processed += 1
                    except Exception as exc:
                        failed += 1
                        log.exception("Proposal %s failed", number)
                        if detail:
                            await browser.screenshot(detail, "proposal-failed")
                            await _mark_failed(sessions, detail.url, listed, str(exc))
                    finally:
                        for extra in page.context.pages:
                            if extra != page:
                                await extra.close()
                    await page.wait_for_timeout(int(get_settings().request_delay_seconds * 1000))
                await _update_job(sessions, job_id, processed_proposals=processed,
                                  failed_proposals=failed)
        try:
            count, path = await export_service.export_contacts_csv(sessions=sessions)
            log.info("CSV export complete: %s row(s) written to %s", count, path)
        except Exception:
            log.exception("CSV export failed after job %s completed", job_id)
        await _update_job(sessions, job_id, job_status="completed", completed_at=datetime.now(UTC))
    except asyncio.CancelledError:
        await _update_job(sessions, job_id, job_status="cancelled", completed_at=datetime.now(UTC))
        raise
    except Exception as exc:
        log.exception("Job %s failed", job_id)
        await _update_job(sessions, job_id, job_status="failed", error_message=str(exc)[:1000],
                          completed_at=datetime.now(UTC))


async def _mark_failed(sessions: Sessions, url: str, listed: dict, error: str) -> None:
    try:
        async with sessions() as session, session.begin():
            await proposal_repository.upsert(session, portal_id_from_url(url), {
                **listed, "detail_url": url, "processing_status": "failed",
                "error_message": error[:1000]})
    except Exception:
        log.exception("Could not record the failed proposal")
