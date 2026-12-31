"""Document preview.

Observed behaviour: 'Preview' sends a public GET to dms/okm/downloadDocument, wraps the bytes
in a blob: URL and shows it in an <iframe> inside an ng-bootstrap modal. So we click Preview,
read that one response, and close the modal.
"""
import asyncio
import logging
from pathlib import Path

from playwright.async_api import Page, Response

from app.core.exceptions import DocumentRetrievalError
from app.services.part_b_extraction_service import DocumentEntry

log = logging.getLogger(__name__)

DOWNLOAD_PATH = "dms/okm/downloadDocument"
MODAL = "ngb-modal-window"
TRANSIENT_HTTP_STATUSES = frozenset({500, 502, 503, 504})
DOWNLOAD_MAX_RETRIES = 2


async def open_document_preview(page: Page, entry: DocumentEntry) -> Response:
    """Click Preview and return the portal's download response."""
    control = page.locator(f'app-download-file[data-scrape-idx="{entry.index}"] span').first
    await control.scroll_into_view_if_needed()
    async with page.expect_response(lambda r: DOWNLOAD_PATH in r.url, timeout=90000) as info:
        await control.click()
    return await info.value


async def retrieve_pdf_content(page: Page, response: Response) -> bytes:
    if response.ok:
        try:
            return await response.body()
        except Exception:  # very large bodies can be evicted from the browser; request the same URL again
            pass
    elif response.status not in TRANSIENT_HTTP_STATUSES:
        raise DocumentRetrievalError(f"Portal returned HTTP {response.status}")

    last_status = response.status
    for attempt in range(1, DOWNLOAD_MAX_RETRIES + 1):
        if not response.ok or attempt > 1:
            log.warning(
                "Retrying PDF download (attempt %s/%s) after HTTP %s",
                attempt, DOWNLOAD_MAX_RETRIES, last_status,
            )
            await asyncio.sleep(1.5 * attempt)
        retry = await page.context.request.get(response.url, timeout=180000)
        if retry.ok:
            return await retry.body()
        last_status = retry.status
        if last_status not in TRANSIENT_HTTP_STATUSES:
            break
    raise DocumentRetrievalError(f"Portal returned HTTP {last_status}")


async def close_preview(page: Page) -> None:
    modal = page.locator(MODAL)
    try:
        await modal.first.wait_for(timeout=10000)
    except Exception:
        return  # no modal opened
    for attempt in range(3):
        close = modal.locator("button.btn-close, button.close, button:has-text('Close'), "
                              "button:has-text('×'), .fa-times, .bi-x-lg").first
        if attempt == 0 and await close.count():
            await close.click()
        else:
            await page.keyboard.press("Escape")
        await page.wait_for_timeout(700)
        if not await modal.count():
            return
    # A static modal that ignores both: remove the overlay from our own view of the page.
    await page.evaluate("""() => { document.querySelectorAll('ngb-modal-window, ngb-modal-backdrop')
        .forEach(e => e.remove()); document.body.classList.remove('modal-open'); }""")


async def process_document_preview(page: Page, entry: DocumentEntry, folder: Path) -> tuple[Path, str]:
    """Return (saved file path, source URL)."""
    try:
        response = await open_document_preview(page, entry)
        content = await retrieve_pdf_content(page, response)
    except DocumentRetrievalError:
        raise
    except Exception as exc:
        raise DocumentRetrievalError(f"Preview failed: {type(exc).__name__}: {exc}"[:500]) from exc
    finally:
        await close_preview(page)
    if not content.startswith(b"%PDF"):
        raise DocumentRetrievalError("Preview did not return a PDF")
    folder.mkdir(parents=True, exist_ok=True)
    # The file name is ours, never taken from the server, so it cannot escape the folder.
    path = folder / f"doc-{entry.index:03d}.pdf"
    path.write_bytes(content)
    return path, response.url
