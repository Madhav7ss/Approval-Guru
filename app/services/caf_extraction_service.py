"""View Proposal -> CAF tab.

Only text rendered on the page is read. The portal masks mobile numbers there, and we keep
them masked (we do not read the unmasked values from the page's background responses).
"""
import logging
from dataclasses import dataclass, field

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


_ALLOWLISTED_PERSON_KEYS = (
    "name",
    "designation",
    "role",
    "organisation",
    "email",
    "address",
    "source_section",
)


def _lookup(source: dict[str, str], *keys: str, contains: str | None = None) -> str | None:
    for key in keys:
        if source.get(key):
            return source[key]
    if contains:
        for key, value in source.items():
            if contains in key and value:
                return value
    return None


@dataclass
class CafData:
    proposal: dict
    organisation: dict
    applicant: dict
    # Extra explicitly allowlisted non-phone CAF fields (never sent raw, never contains mobiles).
    allowlisted_context: dict = field(default_factory=dict)
    allowlisted_people: list[dict] = field(default_factory=list)


def parse_caf_rows(items: list[dict]) -> CafData:
    proposal, organisation, applicant, header = {}, {}, {}, {}
    additional_people: list[dict] = []
    current_person: dict | None = None
    section = ""
    current_heading = ""
    location_columns: list[str] = []
    for item in items:
        if "heading" in item:
            current_heading = clean(item["heading"]) or ""
            heading = current_heading.lower()
            if "registered address" in heading or "correspondence address" in heading:
                # Sub-headings belong to the active organisation/applicant/person block.
                continue
            if current_person:
                additional_people.append(current_person)
                current_person = None
            if "person making application" in heading:
                section = "applicant"
            elif "making application" in heading:
                section = "organisation"
            elif "location details" in heading:
                section = "location"
            elif "project location" in heading or "details of project" in heading:
                section = "project"
            elif any(k in heading for k in (
                "director", "trustee", "partner", "authorised signatory", "authorized signatory",
                "contact person", "key person",
            )):
                section = "extra_person"
                current_person = {"source_section": current_heading}
            elif section == "extra_person":
                section = "other"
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
            if section == "extra_person" and current_person is not None:
                if label in ("name", "person name"):
                    current_person.setdefault("name", value)
                elif label in ("designation", "role"):
                    current_person.setdefault(label, value)
                elif label in ("organisation", "organization", "company"):
                    current_person.setdefault("organisation", value)
                elif label in ("e-mail address", "email", "e-mail"):
                    current_person.setdefault("email", value)
                elif label == "address":
                    current_person.setdefault("address", value)
                continue
            if section == "other":
                continue
            target = {"applicant": applicant, "organisation": organisation}.get(section, header)
            target.setdefault(label, value)

    if current_person:
        additional_people.append(current_person)

    def address(source: dict) -> str | None:
        parts = [source.get(k) for k in ("address", "village /town / city", "district", "state", "pin code")]
        return ", ".join(p for p in parts if p) or None

    name_key = next((k for k in organisation if "name of the company" in k), "")
    proposal.update(
        proposal_number=_lookup(header, "proposal no", "proposal number"),
        single_window_number=_lookup(
            header,
            "single window number",
            "single window no",
            "1.4. project id (single window number)",
            "project id (single window number)",
            contains="single window number",
        ),
        project_name=_lookup(
            header,
            "name of the project",
            "project name",
            "1.1. name of the project",
            contains="name of the project",
        ),
        sector=header.get("sector"),
        state=header.get("state") or organisation.get("state"),
        submission_date=header.get("submission date"),
    )
    proposal.setdefault("district", organisation.get("district"))

    org_legal_status = _lookup(
        organisation,
        "2.1. legal status of the company/organization/user agency",
        "legal status of the company/organization/user agency",
        "legal status",
        contains="legal status",
    )
    extra_proposal = {
        k: v for k, v in {
            "project_description": _lookup(
                header,
                "1.5. description of project",
                "description of project",
                contains="description of project",
            ),
            "project_category": _lookup(header, "project category"),
            "proposal_for": _lookup(
                header,
                "proposal for",
                "1.2. project proposal for",
                "project proposal for",
            ),
        }.items() if v
    }
    extra_org = {"legal_status": org_legal_status} if org_legal_status else {}
    allowlisted_context = {
        k: v for k, v in {"proposal": extra_proposal, "organisation": extra_org}.items() if v
    }
    allowlisted_people = [
        {k: person[k] for k in _ALLOWLISTED_PERSON_KEYS if person.get(k)}
        for person in additional_people
        if person.get("name")
    ]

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
        allowlisted_context=allowlisted_context,
        allowlisted_people=allowlisted_people,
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
