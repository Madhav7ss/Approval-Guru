"""View Proposal -> CAF tab.

Only text rendered on the page is read. The portal masks mobile numbers there, and we keep
them masked (we do not read the unmasked values from the page's background responses).
"""
import logging
from dataclasses import dataclass

from playwright.async_api import Page

from app.core.exceptions import PortalStructureError
from app.services.portal_browser_service import settle
from app.utils.text_processing import clean

log = logging.getLogger(__name__)

# Headings and table rows of the visible page, in document order.
_ROWS_JS = """() => [...document.querySelectorAll('h4, h6, tr')]
  .filter(e => e.offsetParent !== null)
  .map(e => e.tagName === 'TR'
      ? {cells: [...e.cells].map(c => c.innerText.trim()), header: !!e.querySelector('th')}
      : {heading: e.innerText.trim()})"""


@dataclass
class CafData:
    proposal: dict
    organisation: dict
    applicant: dict


def parse_caf_rows(items: list[dict]) -> CafData:
    proposal, organisation, applicant, header = {}, {}, {}, {}
    section = ""
    location_columns: list[str] = []
    for item in items:
        if "heading" in item:
            heading = item["heading"].lower()
            if "person making application" in heading:
                section = "applicant"
            elif "making application" in heading:
                section = "organisation"
            elif "location details" in heading:
                section = "location"
            elif "project location" in heading or "details of project" in heading:
                section = "project"
            continue
        cells = item["cells"]
        if section == "location":
            if "District" in cells:
                location_columns = cells
            elif location_columns and len(cells) == len(location_columns) and not proposal.get("district"):
                proposal["district"] = clean(dict(zip(location_columns, cells)).get("District"))
            continue
        for label, value in zip(cells[::2], cells[1::2]):
            label, value = label.rstrip(": ").strip().lower(), clean(value)
            if not label or value is None:
                continue
            target = {"applicant": applicant, "organisation": organisation}.get(section, header)
            target.setdefault(label, value)

    def address(source: dict) -> str | None:
        parts = [source.get(k) for k in ("address", "village /town / city", "district", "state", "pin code")]
        return ", ".join(p for p in parts if p) or None

    name_key = next((k for k in organisation if k.startswith("name of the company")), "")
    proposal.update(
        proposal_number=header.get("proposal no") or header.get("proposal number"),
        single_window_number=header.get("single window number") or header.get("single window no"),
        project_name=header.get("name of the project") or header.get("project name"),
        sector=header.get("sector"),
        state=header.get("state") or organisation.get("state"),
        submission_date=header.get("submission date"),
    )
    proposal.setdefault("district", organisation.get("district"))
    return CafData(
        proposal={k: v for k, v in proposal.items() if v},
        organisation={
            "organisation_name": organisation.get(name_key) or header.get("project proponent name"),
            "address": address(organisation), "email": organisation.get("e-mail address"),
            "mobile_number": organisation.get("mobile number"),
            "landline_number": organisation.get("landline number")},
        applicant={
            "applicant_name": applicant.get("name"), "designation": applicant.get("designation"),
            "mobile_number": applicant.get("mobile number"), "email": applicant.get("e-mail address"),
            "address": address(applicant)},
    )


async def open_view_proposal(page: Page) -> Page:
    """Click 'View Proposal' on the detail page; follow a new tab if one opens."""
    before = set(page.context.pages)
    await page.locator("a, button").filter(has_text="View Proposal").first.click()
    await settle(page, 3000)
    opened = [p for p in page.context.pages if p not in before]
    target = opened[0] if opened else page
    await target.locator("a.nav-link", has_text="CAF").wait_for()
    return target


async def extract_caf(page: Page) -> CafData:
    await page.locator("a.nav-link", has_text="CAF").click()
    await page.get_by_text("Details of the person making application").wait_for()
    await settle(page, 2000)
    data = parse_caf_rows(await page.evaluate(_ROWS_JS))
    if not data.organisation["organisation_name"] and not data.applicant["applicant_name"]:
        raise PortalStructureError("CAF tab rendered but no company or applicant fields were found")
    log.info("CAF extracted")
    return data
