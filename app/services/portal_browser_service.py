"""Chromium lifecycle and small helpers for the Angular single-page portal."""
import logging
from datetime import datetime

from playwright.async_api import Page, async_playwright

from app.core.config import get_settings

log = logging.getLogger(__name__)

LOADERS = ".ngx-spinner-overlay, ngx-spinner .overlay, .spinner-border"


class PortalBrowser:
    def __init__(self, headless: bool | None = None):
        self.settings = get_settings()
        self.headless = self.settings.headless if headless is None else headless

    async def __aenter__(self) -> "PortalBrowser":
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self.headless)
        self.context = await self._browser.new_context(
            viewport={"width": 1600, "height": 900}, accept_downloads=False)
        self.context.set_default_timeout(self.settings.navigation_timeout_seconds * 1000)
        self.page = await self.context.new_page()
        log.info("Browser launched (headless=%s)", self.headless)
        return self

    async def __aexit__(self, *exc) -> None:
        await self._browser.close()
        await self._playwright.stop()

    async def goto(self, page: Page, url: str) -> None:
        log.info("Navigating to %s", url)
        await page.goto(url, wait_until="domcontentloaded")
        await settle(page)

    async def screenshot(self, page: Page, label: str) -> None:
        folder = self.settings.data_dir / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S}-{label}.png"
        try:
            await page.screenshot(path=path)
            log.info("Screenshot saved: %s", path)
        except Exception as exc:
            log.warning("Screenshot failed: %s", exc)


async def settle(page: Page, pause_ms: int = 1000) -> None:
    """Give Angular time to render and wait for any loading spinner to disappear."""
    await page.wait_for_timeout(pause_ms)
    try:
        await page.locator(LOADERS).first.wait_for(state="hidden", timeout=30000)
    except Exception:
        log.debug("Spinner still visible after 30s; continuing")
