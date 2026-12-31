"""Orchestrates one proposal end to end, and a whole search job."""
import asyncio
import logging
from datetime import UTC, datetime
from urllib.parse import parse_qs, urljoin, urlsplit

from playwright.async_api import Page
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.exceptions import DocumentRetrievalError
from app.database.connection import SessionLocal
from app.models import ScrapingJob
from app.repositories import (applicant_repository, contact_repository, document_repository,
                              proposal_repository)
from app.schemas.scraping import StartScrapingRequest
from app.services import (caf_extraction_service, export_service, offline_analysis_service,
                          page_triage_service, part_b_extraction_service, pdf_preview_service,
                          proposal_service, search_service)
from app.services.contact_association_service import CafIdentity, associate
from app.services.contact_extraction_service import extract_contacts
from app.services.image_ocr_service import image_to_text
from app.services.pdf_extraction_service import extract_pdf
from app.services.portal_browser_service import PortalBrowser, settle
from app.utils.image_files import save_data_uri

log = logging.getLogger(__name__)
Sessions = async_sessionmaker[AsyncSession]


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
    return CafIdentity(
        a.get("applicant_name"),
        a.get("designation"),
        a.get("email"),
        o.get("organisation_name"),
        o.get("email"),
    )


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

    settings = get_settings()
    use_llm = settings.extraction_mode in {"llm", "hybrid"}
    identity = identity_from(caf)
    folder = settings.data_dir / "documents" / portal_id
    failures = 0

    all_entries = await part_b_extraction_service.discover_documents(page)

    async def _download_and_save_entry(entry) -> int | None:
        nonlocal failures
        async with sessions() as session, session.begin():
            document = await document_repository.get_or_create(
                session, proposal_id, entry.section, entry.document_name, entry.file_name)
            document.document_type, document.description = entry.document_type, entry.description
            if document.extraction_status == "extracted":
                return None
            document_id = document.id
            if entry.document_type != "pdf":
                document.extraction_status = "skipped_not_pdf"
                return None

        status, error, pages, source_url, path = (
            ("downloaded" if use_llm else "extracted"), None, None, None, None
        )
        contacts = []
        try:
            path, source_url = await pdf_preview_service.process_document_preview(
                page, entry, folder / str(document_id))
            if not use_llm:
                text = await asyncio.to_thread(extract_pdf, path)
                pages = text.page_count
                contacts = [(c, associate(c, identity)) for c in extract_contacts(text.pages)]
                if text.pages_needing_ocr:
                    status = "needs_ocr"
                    error = f"{text.pages_needing_ocr} scanned page(s) not read (check Tesseract)"
                log.info("Document %s: %s pages, %s contacts", document_id, pages, len(contacts))
            else:
                log.info("Document %s downloaded for LLM analysis", document_id)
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
            if not use_llm:
                await contact_repository.replace_for_document(
                    session, proposal_id, document.id, contacts
                )
        await page.wait_for_timeout(int(settings.request_delay_seconds * 1000))
        return document_id if status == "downloaded" and path is not None else None

    if use_llm:
        priority_entries = [
            e for e in all_entries
            if e.document_type == "pdf"
            and offline_analysis_service.is_priority_contact_letter(
                e.document_name, e.file_name, e.description
            )
        ]
        other_entries = [e for e in all_entries if e not in priority_entries]
        # Order remaining PDFs Tier 1 -> Tier 2 -> Tier 3 (non-PDFs skipped cleanly).
        other_entries.sort(
            key=lambda e: (
                page_triage_service.classify_document_tier(e.document_name, e.file_name)
                if e.document_type == "pdf"
                else 99,
                e.index,
            )
        )

        # Step 1: Check Undertaking / Covering Letter FIRST before downloading any other PDF.
        if priority_entries:
            log.info("Checking %s priority letter(s) first (Undertaking / Covering Letter)",
                     len(priority_entries))
            for entry in priority_entries:
                await _download_and_save_entry(entry)
            priority_report = await offline_analysis_service.analyze_proposal(
                sessions, proposal_id, settings=settings, only_priority_letters=True
            )
            found_types = await offline_analysis_service.verified_contact_types(
                sessions, proposal_id
            )
            if settings.stop_when_mobile_and_email_found and {"mobile", "email"} <= found_types:
                log.info(
                    "Proposal %s: valid mobile & email found in priority letter(s); "
                    "skipping %s remaining document(s)",
                    proposal_id, len(other_entries),
                )
                async with sessions() as session, session.begin():
                    docs = await document_repository.list_for_proposal(session, proposal_id)
                    for doc in docs:
                        if doc.extraction_status == "downloaded" and doc.llm_extraction_status == "analyzed":
                            doc.extraction_status = "extracted"
                    proposal = await proposal_repository.find(session, portal_id)
                    if proposal is not None:
                        proposal.processing_status = "completed"
                return proposal_id
            if priority_report.processing_status == "budget_exceeded":
                return proposal_id
            if found_types:
                missing = "email" if "mobile" in found_types else "mobile"
                log.info(
                    "Proposal %s: found valid %s in priority letter(s); "
                    "pipelining remaining docs to find valid %s",
                    proposal_id, ", ".join(sorted(found_types)), missing,
                )

        # Step 2: Pipelined background download (max 2 queued) + sequential LLM analysis.
        # Stops downloading AND stops calling the LLM the instant valid mobile + email exist
        # (or when budget_exceeded is hit).
        queue: asyncio.Queue[int | None] = asyncio.Queue(maxsize=2)
        stop_event = asyncio.Event()
        budget_exceeded = False
        had_analysis_error = False

        async def _put_unless_stopped(item: int | None) -> bool:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(queue.put(item), timeout=0.2)
                    return True
                except TimeoutError:
                    continue
            return False

        async def _downloader() -> None:
            try:
                for entry in other_entries:
                    if stop_event.is_set():
                        log.info("Proposal %s: stop requested; skipping remaining downloads", proposal_id)
                        break
                    doc_id = await _download_and_save_entry(entry)
                    if doc_id is not None:
                        if not await _put_unless_stopped(doc_id):
                            break
            finally:
                # Always wake the analyzer with a sentinel if it is still waiting.
                while True:
                    try:
                        queue.put_nowait(None)
                        break
                    except asyncio.QueueFull:
                        if stop_event.is_set():
                            break
                        await asyncio.sleep(0.1)

        async def _analyzer() -> None:
            nonlocal budget_exceeded, had_analysis_error
            try:
                while True:
                    doc_id = await queue.get()
                    if doc_id is None:
                        break
                    if stop_event.is_set():
                        continue
                    doc_report = await offline_analysis_service.analyze_proposal(
                        sessions,
                        proposal_id,
                        settings=settings,
                        target_document_ids={doc_id},
                    )
                    if doc_report.processing_status == "budget_exceeded":
                        budget_exceeded = True
                        stop_event.set()
                        break
                    if doc_report.failed_docs or doc_report.partial_error_docs:
                        had_analysis_error = True
                    if (
                        settings.stop_when_mobile_and_email_found
                        and await offline_analysis_service.has_verified_mobile_and_email(
                            sessions, proposal_id
                        )
                    ):
                        log.info(
                            "Proposal %s: valid mobile & email now found (doc %s); "
                            "stopping further downloads and LLM calls",
                            proposal_id, doc_id,
                        )
                        stop_event.set()
                        break
            finally:
                stop_event.set()

        await asyncio.gather(_downloader(), _analyzer())

        if budget_exceeded:
            return proposal_id
        found_all = await offline_analysis_service.has_verified_mobile_and_email(
            sessions, proposal_id
        )
        async with sessions() as session, session.begin():
            docs = await document_repository.list_for_proposal(session, proposal_id)
            for doc in docs:
                if doc.extraction_status == "downloaded" and doc.llm_extraction_status == "analyzed":
                    doc.extraction_status = "extracted"
            proposal = await proposal_repository.find(session, portal_id)
            if proposal is not None:
                if found_all or (not failures and not had_analysis_error):
                    proposal.processing_status = "completed"
                else:
                    proposal.processing_status = "completed_with_errors"
        return proposal_id

    for entry in all_entries:
        await _download_and_save_entry(entry)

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
            if total > 10:
                await proposal_service.set_page_size(page)

            # Collect the full proposal list first before opening individual proposals.
            all_rows = await proposal_service.collect_result_list(page)
            current_page_index = max((r.get("_page_index", 0) for r in all_rows), default=0)
            target = (
                min(len(all_rows), request.max_proposals)
                if request.max_proposals
                else len(all_rows)
            )
            selected = all_rows[:target]
            await _update_job(sessions, job_id, job_status="running", total_proposals=target)
            log.info("%s total result(s) listed (%s unique collected), processing %s",
                     total, len(all_rows), target)

            for raw_item in selected:
                page_index = int(raw_item.get("_page_index", 0))
                href = raw_item.get("_href")
                listed = {k: v for k, v in raw_item.items() if not k.startswith("_")}
                number = listed["proposal_number"]
                async with sessions() as session:
                    existing = await proposal_repository.find(session, number=number)
                if existing and existing.processing_status == "completed" and not request.refresh:
                    processed += 1
                else:
                    detail = None
                    try:
                        if href:
                            detail = await page.context.new_page()
                            await browser.goto(detail, urljoin(page.url, href))
                        else:
                            if current_page_index != page_index:
                                await proposal_service.go_to_page(page, page_index)
                                current_page_index = page_index
                            link = await proposal_service.find_row_link(page, number)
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
            total_csv, valid_csv = await export_service.export_csvs(sessions=sessions)
            log.info("CSV export complete: %s total row(s), %s valid row(s)",
                     total_csv, valid_csv)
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
