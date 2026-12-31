"""Search-result rows: parsing and pagination, using the portal's own table controls."""
import logging
import re
from collections.abc import AsyncIterator

from playwright.async_api import Locator, Page

from app.services.portal_browser_service import settle
from app.services.search_service import RESULTS_TABLE
from app.utils.text_processing import clean

log = logging.getLogger(__name__)


def parse_result_row(cells: dict[str, str]) -> dict:
    """`cells` maps column header -> cell text."""
    details = cells.get("Proposal Details", "")

    def field(label: str) -> str | None:
        m = re.search(rf"{label}\s*:\s*\n?\s*([^\n]+)", details)
        return clean(m[1]) if m else None

    return {
        "proposal_number": clean(cells.get("Proposal No.")),
        "project_name": clean(cells.get("Project Name")),
        "organisation_name": clean(cells.get("Project Proponent") or cells.get("User Agency")),
        "state": clean(cells.get("Location")),
        "sector": field("Sector"),
        "issuing_authority": clean(cells.get("Issuing Authority")),
        "proposal_status": clean(cells.get("Proposal Status")),
        "submission_date": field("Date of Submission"),
    }


async def total_results(page: Page) -> int:
    text = await page.get_by_text(re.compile(r"Total\s+\d+\s+No\. of results")).first.inner_text()
    return int(re.search(r"\d+", text)[0])


async def set_page_size(page: Page, size: str = "100") -> None:
    select = page.locator("select:has(option:text-is('100'))").first
    try:
        await select.select_option(label=size, timeout=10000)
        await settle(page, 3000)
        await page.locator(f"{RESULTS_TABLE} tbody tr").first.wait_for()
    except Exception as exc:
        log.warning("Could not change page size, paging 10 at a time: %s", exc)


async def _wait_for_table_change(page: Page, rows: Locator, first_before: str) -> bool:
    for _ in range(60):
        await page.wait_for_timeout(500)
        if await rows.count() and await rows.first.inner_text() != first_before:
            return True
    return False


async def collect_result_list(page: Page) -> list[dict]:
    """Paginate through ALL search-result pages first and collect unique proposal rows.

    Each returned item contains parsed row columns plus:
      - `_page_index`: 0-based paginator page index where the row appeared.
      - `_href`: optional link href attribute (None when portal uses JS click only).
    """
    collected: list[dict] = []
    seen: set[str] = set()
    page_index = 0
    while True:
        table = page.locator(RESULTS_TABLE).first
        headers = [" ".join(h.split()) for h in await table.locator("thead th").all_inner_texts()]
        rows = table.locator("tbody tr")
        for i in range(await rows.count()):
            row = rows.nth(i)
            values = await row.locator("td").all_inner_texts()
            parsed = parse_result_row(dict(zip(headers, values)))
            number = parsed.get("proposal_number")
            if not number or number in seen:
                continue
            seen.add(number)
            link = row.locator("td").nth(1).locator("a").first
            href = await link.get_attribute("href") if await link.count() else None
            if href and href.strip().lower().startswith("javascript:"):
                href = None
            parsed["_page_index"] = page_index
            parsed["_href"] = href.strip() if href and href.strip() else None
            collected.append(parsed)
        next_button = page.locator("button.mat-paginator-navigation-next")
        if not await next_button.count() or await next_button.first.is_disabled():
            return collected
        first_before = await rows.first.inner_text()
        await next_button.first.click()
        if not await _wait_for_table_change(page, rows, first_before):
            log.warning("Next page did not load while collecting list; stopping pagination")
            return collected
        page_index += 1


async def go_to_page(page: Page, target_page_index: int) -> None:
    """Return to page 0 then step forward to `target_page_index` using paginator controls."""
    rows = page.locator(RESULTS_TABLE).first.locator("tbody tr")
    first_btn = page.locator("button.mat-paginator-navigation-first")
    prev_btn = page.locator("button.mat-paginator-navigation-previous")
    next_btn = page.locator("button.mat-paginator-navigation-next")

    if await first_btn.count() and not await first_btn.first.is_disabled():
        first_before = await rows.first.inner_text()
        await first_btn.first.click()
        await _wait_for_table_change(page, rows, first_before)
    else:
        while await prev_btn.count() and not await prev_btn.first.is_disabled():
            first_before = await rows.first.inner_text()
            await prev_btn.first.click()
            if not await _wait_for_table_change(page, rows, first_before):
                break

    for _ in range(target_page_index):
        if not await next_btn.count() or await next_btn.first.is_disabled():
            break
        first_before = await rows.first.inner_text()
        await next_btn.first.click()
        if not await _wait_for_table_change(page, rows, first_before):
            break


async def find_row_link(page: Page, proposal_number: str) -> Locator:
    """Return the proposal link on the current page matching `proposal_number`."""
    row = page.locator(f"{RESULTS_TABLE} tbody tr", has_text=proposal_number).first
    return row.locator("td").nth(1).locator("a").first


async def iter_result_rows(page: Page) -> AsyncIterator[tuple[dict, Locator]]:
    """Yield (parsed row, proposal-number link) across all pages."""
    while True:
        table = page.locator(RESULTS_TABLE).first
        headers = [" ".join(h.split()) for h in await table.locator("thead th").all_inner_texts()]
        rows = table.locator("tbody tr")
        for i in range(await rows.count()):
            row = rows.nth(i)
            values = await row.locator("td").all_inner_texts()
            yield parse_result_row(dict(zip(headers, values))), row.locator("td").nth(1).locator("a").first
        next_button = page.locator("button.mat-paginator-navigation-next")
        if not await next_button.count() or await next_button.first.is_disabled():
            return
        first_before = await rows.first.inner_text()
        await next_button.first.click()
        if not await _wait_for_table_change(page, rows, first_before):
            log.warning("Next page did not load; stopping pagination")
            return
