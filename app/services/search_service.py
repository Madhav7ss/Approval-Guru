"""Track Your Proposal -> Advanced Search."""
import asyncio
import logging
import re

from playwright.async_api import Page

from app.core.config import get_settings
from app.core.exceptions import CaptchaTimeoutError, PortalStructureError
from app.schemas.scraping import SearchFilters
from app.services.image_ocr_service import image_to_text
from app.services.portal_browser_service import LOADERS, PortalBrowser, settle
from app.utils.image_files import save_data_uri
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

log = logging.getLogger(__name__)

TRACK_ROUTE = "#/trackYourProposal/V1"
RESULTS_TABLE = "table:has(th:text-is('Proposal No.'))"


def control(page: Page, name: str):
    return page.locator(f'[formcontrolname="{name}"]')


async def select_by_text(page: Page, name: str, wanted: str) -> None:
    """Choose an option by its visible text, waiting for dependent dropdowns to fill."""
    select = control(page, name)
    await select.wait_for()
    options: dict[str, str] = {}
    for _ in range(40):
        pairs = await select.locator("option").evaluate_all(
            "els => els.map(e => [e.textContent.trim(), e.value])")
        options = {text.casefold(): value for text, value in pairs}
        if wanted.casefold() in options:
            await select.select_option(value=options[wanted.casefold()])
            await settle(page)
            return
        await page.wait_for_timeout(500)
    raise PortalStructureError(f"'{wanted}' is not an option of {name}. Available: {sorted(options)}")


async def open_advanced_search(browser: PortalBrowser) -> Page:
    page = browser.page
    await browser.goto(page, get_settings().portal_url + TRACK_ROUTE)
    await page.get_by_role("button", name="Show Advance Search").click()
    await control(page, "majorClearanceType").wait_for()
    return page


async def apply_filters(page: Page, filters: SearchFilters) -> None:
    # Order matters: later dropdowns appear or fill after earlier ones.
    dropdowns = [("majorClearanceType", filters.clearance_type),
                 ("issueAuthority", filters.issuing_authority), ("state", filters.state),
                 ("EcSectors", filters.sector), ("activityId", filters.activity),
                 ("year", filters.year), ("proposalType", filters.proposal_type),
                 ("proposalStatus", filters.proposal_status)]
    for name, value in dropdowns:
        if value:
            log.info("Applying filter %s=%s", name, value)
            await select_by_text(page, name, value)
    if filters.start_date:
        await control(page, "startDate").fill(filters.start_date.isoformat())
    if filters.end_date:
        await control(page, "endDate").fill(filters.end_date.isoformat())
    if filters.text:
        await control(page, "text").fill(filters.text)

async def get_image_src(page) -> str:
    image = page.locator(".captcha-image img")
    image_src = await image.get_attribute("src")

    print("CAPTCHA Image SRC:", image_src)
    return image_src

async def click_search_button(page):
    """Click the Search button on the advanced search form."""

    search_button = page.get_by_role(
        "button",
        name="Search",
        exact=True
    )

    await search_button.click()

    print("Search button clicked successfully.")

async def enter_captcha(page, captcha_value: str):
    """Keep only letters and numbers, then enter CAPTCHA."""

    cleaned_value = re.sub(r"[^a-zA-Z0-9]", "", captcha_value)

    captcha_input = page.locator(
        'input[formcontrolname="typedCatcha"]'
    )

    await captcha_input.fill(cleaned_value)

    print("CAPTCHA entered:", cleaned_value)

    return cleaned_value

async def _loader_visible(page: Page) -> bool:
    loaders = page.locator(LOADERS)
    for i in range(await loaders.count()):
        if await loaders.nth(i).is_visible():
            return True
    return False

async def handle_captcha(page) -> bool:
    """Capture CAPTCHA, and retry after refresh."""

    captcha_error = page.get_by_text(
        "CAPTCHA does not match, please try again.",
        exact=True
    )

    while True:
        # Get the latest CAPTCHA image
        captcha_src = await get_image_src(page)
        captcha_path = save_data_uri(
                captcha_src,
                "data/images",
                "captcha"
        )
        captcha = await image_to_text(captcha_path)  # prints the CAPTCHA image src
        print("CAPTCHA text:", captcha)

        await enter_captcha(page, captcha)

        await click_search_button(page)

        try:
            await captcha_error.wait_for(
                state="visible",
                timeout=5000
            )

            print("CAPTCHA validation failed. Refreshing...")

            await page.locator(".captcha-refresh").click()
            await page.wait_for_timeout(500)

            continue

        except PlaywrightTimeoutError:
            print("CAPTCHA error not detected.")
            return True
        


async def wait_for_results(page: Page, resume: asyncio.Event | None = None) -> bool:
    """Wait until search results load or the portal reports no results.

    If `resume` is given, also wait for it (set by POST /continue).
    """
    log.info("Waiting for search results")
    timeout = get_settings().captcha_timeout_seconds
    results = page.locator(f"{RESULTS_TABLE} tbody tr").first
    empty = page.get_by_text("No result found")
    empty_hits = 0
    try:
        async with asyncio.timeout(timeout):
            while True:
                if resume is None or resume.is_set():
                    if await results.is_visible():
                        log.info("Search results loaded")
                        return True
                    if await _loader_visible(page):
                        empty_hits = 0
                    elif await empty.is_visible():
                        empty_hits += 1
                        if empty_hits >= 3:
                            return False
                    else:
                        empty_hits = 0
                await page.wait_for_timeout(1000)
    except TimeoutError as exc:
        raise CaptchaTimeoutError(f"No search results after {timeout} seconds") from exc
