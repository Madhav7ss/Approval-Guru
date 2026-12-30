"""Decide who a contact belongs to, using only evidence printed near it.

The nearest preceding "anchor" (a person name or a role label) within a few lines owns the
contact. A contact with no anchor stays Unknown. Nothing is guessed from similarity alone.
"""
import re
from dataclasses import dataclass

from app.services.contact_extraction_service import FoundContact
from app.utils.text_processing import HONORIFICS, company_tokens, name_tokens
from app.utils.validators import matches_masked

APPLICANT = "Applicant Contact"
COMPANY = "Company Contact"
PROJECT = "Project Contact"
CONSULTANT = "Environmental Consultant Contact"
OTHER = "Other Named Person"
UNKNOWN = "Unknown Association"

SCORES = {"High": 0.9, "Medium": 0.6, "Low": 0.2}
NEAR_LINES = 2
MAX_LINES = 6

_NAME = r"[A-Z][A-Za-z]*\.?(?:[ \t]*[A-Z][A-Za-z]*\.?){0,3}"
PERSON_RE = re.compile(rf"\b{HONORIFICS}\b\.?[ \t]*(?P<name>{_NAME})")
LABELLED_RE = re.compile(
    rf"(?i:contact[ \t]+person|authori[sz]ed[ \t]+(?:signatory|person|representative)|"
    rf"name[ \t]+of[ \t]+the[ \t]+applicant)[ \t]*[:\-|][ \t]*(?:{HONORIFICS}\.?[ \t]*)?(?P<name>{_NAME})")
ROLE_RE = re.compile(
    r"\b(site[ \t-]+(?:engineer|manager|in[ \t-]?charge|supervisor)|project[ \t]+(?:manager|"
    r"co-?ordinator|engineer|in[ \t-]?charge)|(?:EHS|environment(?:al)?|safety)[ \t]+(?:officer|"
    r"manager|engineer|head)|nodal[ \t]+officer)\b", re.I)
CONSULTANT_RE = re.compile(r"\b(consultan(?:t|ts|cy)|NABET|EIA[ \t]+co-?ordinator|"
                           r"accredited[ \t]+(?:EIA|organisation))\b", re.I)
DESIGNATION_RE = re.compile(r"\b(managing director|director|proprietor|partner|chairman|"
                            r"president|general manager|manager|secretary|engineer)\b", re.I)


@dataclass
class CafIdentity:
    applicant_name: str | None = None
    designation: str | None = None
    applicant_email: str | None = None
    applicant_mobile_masked: str | None = None
    company_name: str | None = None
    company_email: str | None = None
    company_mobile_masked: str | None = None


@dataclass
class Association:
    category: str
    level: str
    description: str
    evidence: str
    person: str | None = None
    designation: str | None = None
    organisation: str | None = None
    verification: str = "unverified"

    @property
    def score(self) -> float:
        return SCORES[self.level]


@dataclass
class _Anchor:
    end: int
    kind: str  # applicant | person | role
    name: str
    labelled: bool = False


def _applicant_pattern(name: str | None) -> re.Pattern | None:
    tokens = [t for t in name_tokens(name or "")]
    if len([t for t in tokens if len(t) > 2]) == 0 or len(tokens) < 2:
        return None
    gap = r"[\s.,]{1,3}"
    forward, backward = gap.join(tokens), gap.join(reversed(tokens))
    return re.compile(rf"\b(?:{forward}|{backward})\b", re.I)


def _anchors(window: str, caf: CafIdentity) -> list[_Anchor]:
    found: list[_Anchor] = []
    applicant = _applicant_pattern(caf.applicant_name)
    if applicant:
        found += [_Anchor(m.end(), "applicant", caf.applicant_name) for m in applicant.finditer(window)]
    for regex, labelled in ((LABELLED_RE, True), (PERSON_RE, False)):
        for m in regex.finditer(window):
            name = " ".join(m["name"].split()).rstrip(".")
            is_applicant = applicant is not None and applicant.search(name)
            found.append(_Anchor(m.end(), "applicant" if is_applicant else "person",
                                 caf.applicant_name if is_applicant else name, labelled))
    found += [_Anchor(m.end(), "role", " ".join(m[1].split()).title()) for m in ROLE_RE.finditer(window)]
    return found


def _window(contact: FoundContact) -> str:
    """Text before the contact: up to MAX_LINES lines, stopping at a paragraph break."""
    lines = contact.source_text[:contact.start].split("\n")
    kept = [lines[-1]]
    blanks = 0
    for line in reversed(lines[:-1]):
        blanks = blanks + 1 if not line.strip() else 0
        if blanks >= 2 or len(kept) > MAX_LINES:
            break
        if line.strip():
            kept.append(line)
    return "\n".join(reversed(kept))


def associate(contact: FoundContact, caf: CafIdentity) -> Association:
    window = _window(contact)
    line_end = contact.source_text.find("\n", contact.end)
    after = contact.source_text[contact.end:line_end if line_end >= 0 else None]
    evidence = (window + contact.value + after).strip()[-500:]

    anchors = _anchors(window, caf)
    nearest = max(anchors, key=lambda a: (a.end, a.kind == "applicant"), default=None)
    lines_away = window[nearest.end:].count("\n") if nearest else None
    consultant = CONSULTANT_RE.search(window)

    # 1. The same value is shown on the CAF page itself.
    if contact.contact_type == "email":
        if contact.normalised == (caf.applicant_email or "").lower():
            shared = contact.normalised == (caf.company_email or "").lower()
            note = " The CAF lists it for the company too, so it may be a shared mailbox." if shared else ""
            return Association(APPLICANT, "High", "Email is identical to the applicant email on the CAF."
                               + note, evidence, caf.applicant_name, caf.designation,
                               caf.company_name, "matches_caf")
        if contact.normalised == (caf.company_email or "").lower():
            return Association(COMPANY, "High", "Email is identical to the company email on the CAF.",
                               evidence, organisation=caf.company_name, verification="matches_caf")

    masked_applicant = (contact.contact_type == "mobile"
                        and matches_masked(contact.normalised, caf.applicant_mobile_masked))
    masked_company = (contact.contact_type == "mobile"
                      and matches_masked(contact.normalised, caf.company_mobile_masked))

    # 2. The table itself has a NAME column for this row.
    if contact.row_name:
        applicant = _applicant_pattern(caf.applicant_name)
        if applicant and applicant.search(contact.row_name):
            return Association(APPLICANT, "High", "The CAF applicant is named in the same table row.",
                               contact.source_text, caf.applicant_name, caf.designation,
                               caf.company_name, "name_matched")
        shared = [t for t in name_tokens(caf.applicant_name or "")
                  if len(t) > 4 and t in name_tokens(contact.row_name)]
        note = (" Part of the name matches the CAF applicant; this does not confirm they are the "
                "same person.") if shared else ""
        return Association(OTHER, "High", "Named in the same table row." + note, contact.source_text,
                           contact.row_name, contact.row_designation)

    # 3. A name or role printed just before the contact.
    if nearest and nearest.kind == "applicant":
        level = "High" if lines_away <= NEAR_LINES or masked_applicant else "Medium"
        note = " The last digits also match the masked CAF mobile." if masked_applicant else ""
        return Association(APPLICANT, level, "The CAF applicant is named next to this contact." + note,
                           evidence, caf.applicant_name, caf.designation, caf.company_name,
                           "matches_caf" if masked_applicant else "name_matched")

    if masked_applicant and not nearest:
        return Association(APPLICANT, "Medium", "The last digits match the masked applicant mobile on the "
                           "CAF. No name is printed nearby, and a few digits can coincide.", evidence,
                           caf.applicant_name, caf.designation, caf.company_name, "partial_caf_match")

    if consultant:
        person = nearest.name if nearest and nearest.kind == "person" else None
        level = "High" if person and lines_away <= NEAR_LINES else "Medium"
        return Association(CONSULTANT, level, f"'{consultant.group()}' appears next to this contact.",
                           evidence, person)

    if nearest and nearest.kind == "role":
        level = "High" if lines_away <= NEAR_LINES else "Medium"
        return Association(PROJECT, level, f"Labelled with the role '{nearest.name}'. No person is named "
                           "for it.", evidence, designation=nearest.name, organisation=caf.company_name)

    if nearest:  # another named person
        level = "High" if lines_away <= NEAR_LINES and nearest.labelled else "Medium"
        designation = DESIGNATION_RE.search(window[nearest.end:])
        return Association(OTHER, level, "A person other than the CAF applicant is named next to this "
                           "contact.", evidence, nearest.name,
                           designation.group().title() if designation else None)

    # 4. No person or role: company evidence only.
    if masked_company:
        return Association(COMPANY, "Medium", "The last digits match the masked company mobile on the CAF.",
                           evidence, organisation=caf.company_name, verification="partial_caf_match")
    tokens = company_tokens(caf.company_name or "")
    if contact.contact_type == "email" and tokens:
        domain = contact.normalised.split("@")[1]
        if any(token in domain for token in tokens):
            return Association(COMPANY, "Medium", "The email domain contains the company name.",
                               evidence, organisation=caf.company_name)
    if tokens and all(re.search(rf"\b{t}\b", window, re.I) for t in tokens):
        return Association(COMPANY, "Medium", "The company name is printed next to this contact.",
                           evidence, organisation=caf.company_name)

    return Association(UNKNOWN, "Low", "No name, role or company label was found near this contact.",
                       evidence)
