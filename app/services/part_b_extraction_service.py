"""Part B -> Enclosures and Additional Information document discovery."""
import logging
from dataclasses import dataclass

from playwright.async_api import Page

from app.services.portal_browser_service import settle
from app.utils.text_processing import clean

log = logging.getLogger(__name__)

# Tags every visible Preview control with data-scrape-idx so it can be clicked later.
_DOCS_JS = """() => [...document.querySelectorAll('app-download-file')]
  .filter(e => e.offsetParent !== null)
  .map((e, index) => {
    e.setAttribute('data-scrape-idx', index);
    const row = e.closest('tr'), cell = e.closest('td'), table = e.closest('table');
    const tagged = e.closest('[data-verify-id]');
    return {index,
      verifyId: tagged ? tagged.getAttribute('data-verify-id') : '',
      headers: table ? [...table.querySelectorAll('th')].map(h => h.innerText.trim()) : [],
      cells: row ? [...row.cells].map(c => c.innerText.trim()) : [],
      cellText: (cell || e.parentElement).innerText.trim()};
  })"""


@dataclass
class DocumentEntry:
    index: int
    section: str
    document_name: str
    file_name: str
    description: str | None

    @property
    def document_type(self) -> str:
        return self.file_name.rsplit(".", 1)[-1].lower() if "." in self.file_name else "unknown"


def parse_document_entry(raw: dict) -> DocumentEntry:
    cells = [" ".join(c.split()) for c in raw["cells"]]
    file_name = clean(raw["cellText"].replace("Preview", "")) or ""
    headers = {h.lower(): i for i, h in enumerate(raw["headers"])}
    if "additional_information" in raw["verifyId"] or "document name" in headers:
        section = "Additional Information"
        name_at, remark_at = headers.get("document name", 1), headers.get("remark", 2)
        name = cells[name_at] if len(cells) > name_at else file_name
        remark = clean(cells[remark_at]) if len(cells) > remark_at else None
    else:
        section = "Enclosures" if "enclosures" in raw["verifyId"] else "Other"
        name, remark = (cells[0] if cells else file_name), None
    return DocumentEntry(raw["index"], section, (clean(name) or file_name or "Unnamed")[:500],
                         file_name[:300], remark)


async def discover_documents(page: Page) -> list[DocumentEntry]:
    await page.locator("a.nav-link", has_text="Part B").click()
    await settle(page, 3000)
    # Sections load one after another: scroll until the number of documents stops changing.
    previous, stable = -1, 0
    for _ in range(40):
        await page.mouse.wheel(0, 3000)
        await page.wait_for_timeout(700)
        count = await page.locator("app-download-file").count()
        stable = stable + 1 if count == previous else 0
        previous = count
        if stable >= 4:
            break
    documents = [parse_document_entry(r) for r in await page.evaluate(_DOCS_JS)]
    log.info("Part B: %s documents found", len(documents))
    return documents
