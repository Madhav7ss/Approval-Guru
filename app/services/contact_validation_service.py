"""Stage 5: Deterministic validation of LLM-extracted contacts.

Independently normalises and verifies every contact produced by Phase 5:
- Validates mobile/email formats and rejects dummy/non-phone/malformed values.
- Verifies digital contacts actually appear in the source PDF page text (anti-hallucination).
- Verifies scanned contacts have supporting visual evidence whose digits/email match.
- Preserves initial and 300-DPI readings separately; disagreements stay `needs_review`.
- Performs fuzzy person-name and organisation matching against `ProposalIdentityProfile`.
- Downgrades unsupported LLM relationship claims instead of trusting LLM reasoning blindly.
- Deduplicates contacts per `(document_id, normalised_value, page_number)`.

CRITICAL: CAF mobile/landline numbers are NEVER used for matching, validation, or rejection.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal

from app.schemas.llm_extraction import ProposalIdentityProfile, RelationType
from app.services.llm_contact_service import ExtractedContactRecord
from app.utils.text_processing import company_tokens, name_tokens
from app.utils.validators import NOT_A_PHONE_RE, normalise_email, normalise_mobile

NAME_MATCH_THRESHOLD = 0.80
ORG_MATCH_THRESHOLD = 0.75
_SEP_PATTERN = r"[\s\-.)]*"

_GENERIC_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.in", "hotmail.com", "outlook.com", "rediffmail.com",
    "icloud.com", "proton.me", "protonmail.com",
}
_DIRECTOR_DESIGNATION_RE = re.compile(
    r"\b(director|managing\s+director|trustee|partner|proprietor|chairman|chairperson|"
    r"president|secretary|authori[sz]ed\s+signatory|ceo|cfo|md)\b",
    re.I,
)
_STAFF_ROLE_RE = re.compile(
    r"\b(site|project|ehs|environment|safety|nodal|plant|admin|manager|engineer|officer|"
    r"co-?ordinator|supervisor|head|in[\s\-]?charge)\b",
    re.I,
)


@dataclass(frozen=True)
class ValidatedContact:
    document_id: int | None
    page_number: int
    extraction_method: Literal["llm_text", "llm_vision"]
    document_sub_section: str | None
    source_model: str
    raw_value: str
    normalised_value: str
    contact_type: Literal["mobile", "email"]
    associated_person: str | None
    designation: str | None
    associated_organisation: str | None
    relation_to_proposal: RelationType
    original_relation_to_proposal: RelationType
    matched_identity_name: str | None
    name_match_score: float
    org_match_score: float
    co_applicant_confirmed: bool
    evidence_quote: str
    evidence_verified: bool
    confidence: float
    is_visually_ambiguous: bool
    reasoning: str
    initial_reading_value: str | None = None
    high_dpi_reading_value: str | None = None
    readings_agree: bool | None = None
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()
    validation_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RejectedContact:
    document_id: int | None
    page_number: int
    contact_type: Literal["mobile", "email"]
    raw_value: str
    reason: str


@dataclass
class DocumentValidationResult:
    accepted: list[ValidatedContact] = field(default_factory=list)
    rejected: list[RejectedContact] = field(default_factory=list)


def _extract_10_digits(raw: str) -> str:
    digits = re.sub(r"\D", "", raw)
    if len(digits) > 10:
        for prefix in ("0091", "91", "0"):
            if digits.startswith(prefix) and len(digits) - len(prefix) == 10:
                return digits[len(prefix):]
    return digits


def _is_dummy_or_invalid_mobile(raw: str) -> str | None:
    """Return a rejection reason if invalid/dummy/malformed, else normalised +91XXXXXXXXXX."""
    digits = _extract_10_digits(raw)
    if len(digits) != 10:
        return None
    normalised = normalise_mobile(raw)
    return normalised


def _token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def fuzzy_name_match_score(candidate: str | None, target: str | None) -> float:
    """Order-insensitive fuzzy score between two person names (handles initials & typos)."""
    if not candidate or not target:
        return 0.0
    cand_tokens = name_tokens(candidate)
    targ_tokens = name_tokens(target)
    if not cand_tokens or not targ_tokens:
        return 0.0

    # Keep significant tokens (len > 1) for main comparison; keep initials separately.
    cand_sig = [t for t in cand_tokens if len(t) > 1]
    targ_sig = [t for t in targ_tokens if len(t) > 1]
    if not cand_sig or not targ_sig:
        return _token_similarity(" ".join(sorted(cand_tokens)), " ".join(sorted(targ_tokens)))

    # Score every significant candidate token against the best matching target token.
    scores = [max(_token_similarity(ct, tt) for tt in targ_sig) for ct in cand_sig]
    # Also ensure short candidate doesn't falsely match only one token of a multi-part name
    # unless the surname/primary word is very close.
    best_avg = sum(scores) / len(scores)
    if len(cand_sig) == 1 and len(targ_sig) >= 2:
        # Single token like "Kamaraj" matches "Dr. N. Kamaraj" if very close.
        return scores[0] if len(cand_sig[0]) >= 5 else scores[0] * 0.7
    return best_avg


def fuzzy_org_match_score(candidate: str | None, target: str | None) -> float:
    """Token-based fuzzy similarity between organisation names (legal suffixes ignored)."""
    if not candidate or not target:
        return 0.0
    cand_tokens = company_tokens(candidate)
    targ_tokens = company_tokens(target)
    if not cand_tokens or not targ_tokens:
        return 0.0
    matched = [max(_token_similarity(ct, tt) for tt in targ_tokens) for ct in cand_tokens]
    coverage = sum(1 for s in matched if s >= 0.82) / max(1, min(len(cand_tokens), len(targ_tokens)))
    mean_best = sum(matched) / len(matched)
    return max(mean_best, coverage * 0.95 if coverage >= 1.0 else mean_best)


def _best_person_match(
    names: Sequence[str | None],
    profile: ProposalIdentityProfile,
    *,
    role_filter: set[str] | None = None,
) -> tuple[str | None, float]:
    best_name: str | None = None
    best_score = 0.0
    for candidate in names:
        if not candidate:
            continue
        for person in profile.key_people:
            if role_filter and person.role_type not in role_filter:
                continue
            score = fuzzy_name_match_score(candidate, person.name)
            if score > best_score:
                best_score = score
                best_name = person.name
    return best_name, best_score


def _best_org_match(
    candidates: Sequence[str | None],
    targets: Sequence[str],
) -> tuple[str | None, float]:
    best_org: str | None = None
    best_score = 0.0
    for candidate in candidates:
        if not candidate:
            continue
        for target in targets:
            score = fuzzy_org_match_score(candidate, target)
            if score > best_score:
                best_score = score
                best_org = target
    return best_org, best_score


def _email_domain_matches_org(email: str, targets: Sequence[str]) -> tuple[str | None, float]:
    if "@" not in email:
        return None, 0.0
    domain = email.split("@", 1)[1].lower()
    if domain in _GENERIC_EMAIL_DOMAINS:
        return None, 0.0
    domain_stem = domain.split(".", 1)[0]
    for target in targets:
        tokens = company_tokens(target)
        if any(len(tok) >= 4 and tok in domain_stem for tok in tokens):
            return target, 0.85
    return None, 0.0


def _verify_digital_evidence(
    contact_type: Literal["mobile", "email"],
    normalised_value: str,
    page_text: str,
) -> tuple[bool, str | None]:
    if not page_text.strip():
        return False, "empty_page_text"
    if contact_type == "email":
        collapsed_page = re.sub(r"\s+", "", page_text).lower()
        if normalised_value.lower() in page_text.lower() or normalised_value.lower() in collapsed_page:
            return True, None
        return False, "email_not_found_in_page_text"

    digits10 = _extract_10_digits(normalised_value)
    pattern = re.compile(rf"(?<!\d)(?:(?:\+|00)?91{_SEP_PATTERN}|0{_SEP_PATTERN})?"
                         + _SEP_PATTERN.join(digits10)
                         + r"(?!\d)")
    matches = list(pattern.finditer(page_text))
    if not matches:
        return False, "mobile_digits_not_found_in_page_text"
    # Reject if every occurrence is explicitly labelled as a non-phone number (GSTIN, A/c, Fax).
    has_non_blocked = any(
        not NOT_A_PHONE_RE.search(page_text[max(0, m.start() - 30):m.start()])
        for m in matches
    )
    if not has_non_blocked:
        return False, "non_phone_label_context"
    return True, None


def _verify_scanned_evidence(
    contact_type: Literal["mobile", "email"],
    normalised_value: str,
    evidence_quote: str,
    readings_agree: bool | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    quote = (evidence_quote or "").strip()
    if not quote:
        return False, ["missing_visual_evidence"]

    if readings_agree is False:
        # Preserve both readings; cannot verify a single value automatically.
        return False, ["initial_and_300dpi_readings_disagree"]

    if contact_type == "email":
        collapsed_quote = re.sub(r"\s+", "", quote).lower()
        if normalised_value.lower() in quote.lower() or normalised_value.lower() in collapsed_quote:
            return True, []
        return False, ["evidence_email_mismatch"]

    expected_digits = _extract_10_digits(normalised_value)
    quote_digit_runs = re.findall(r"\d[\d\s\-.)]{8,}\d", quote)
    matched = any(
        expected_digits in re.sub(r"\D", "", run)
        for run in quote_digit_runs
    )
    if matched:
        return True, []
    # Also check compact digits inside the quote if separators differed.
    if expected_digits in re.sub(r"\D", "", quote):
        return True, []
    reasons.append("evidence_digits_mismatch")
    return False, reasons


def _validate_relationship(
    *,
    relation: RelationType,
    contact_type: Literal["mobile", "email"],
    normalised_value: str,
    associated_person: str | None,
    designation: str | None,
    associated_organisation: str | None,
    matched_identity_name: str | None,
    profile: ProposalIdentityProfile,
    name_threshold: float,
    org_threshold: float,
) -> tuple[RelationType, str | None, float, float, bool, list[str], list[str]]:
    """Verify LLM-claimed relationship against ProposalIdentityProfile.

    Returns:
      (final_relation, matched_name, name_score, org_score,
       co_applicant_confirmed, review_reasons, notes)
    """
    person_candidates = [associated_person, matched_identity_name]
    org_candidates = [associated_organisation, matched_identity_name]
    known_emails = {e.strip().lower() for e in profile.known_emails if e and e.strip()}

    primary_orgs = list(profile.company_names)
    co_orgs = [*profile.co_applicant_entities, *profile.parent_organisations]
    all_proposal_orgs = [*primary_orgs, *co_orgs]

    review_reasons: list[str] = []
    notes: list[str] = []

    person_match, person_score = _best_person_match(person_candidates, profile)
    app_match, app_score = _best_person_match(
        person_candidates, profile, role_filter={"applicant"}
    )
    primary_org_match, primary_org_score = _best_org_match(org_candidates, primary_orgs)
    co_org_match, co_org_score = _best_org_match(org_candidates, co_orgs)

    email_org_match, email_org_score = (
        _email_domain_matches_org(normalised_value, all_proposal_orgs)
        if contact_type == "email"
        else (None, 0.0)
    )
    exact_caf_email = contact_type == "email" and normalised_value.lower() in known_emails

    best_org_match = (
        primary_org_match if primary_org_score >= co_org_score else co_org_match
    )
    best_org_score = max(primary_org_score, co_org_score)
    if email_org_score > best_org_score:
        best_org_match, best_org_score = email_org_match, email_org_score

    co_applicant_confirmed = co_org_score >= org_threshold or (
        email_org_match in co_orgs and email_org_score >= org_threshold
    )

    if relation == "caf_applicant":
        if app_score >= name_threshold:
            return (relation, app_match, app_score, best_org_score, co_applicant_confirmed, [], [])
        if person_score >= name_threshold:
            return (relation, person_match, person_score, best_org_score, co_applicant_confirmed, [], [])
        if exact_caf_email:
            return (relation, matched_identity_name, 1.0, best_org_score, co_applicant_confirmed, [],
                    ["matched_known_caf_email"])
        review_reasons.append("unsupported_caf_applicant_claim")
        notes.append("Downgraded from caf_applicant to unknown (no CAF identity match)")
        return ("unknown", None, person_score, best_org_score, co_applicant_confirmed,
                review_reasons, notes)

    if relation == "director_or_signatory":
        if person_score >= name_threshold:
            return (relation, person_match, person_score, best_org_score, co_applicant_confirmed, [], [])
        if (
            designation
            and _DIRECTOR_DESIGNATION_RE.search(designation)
            and best_org_score >= org_threshold
        ):
            return (relation, best_org_match, person_score, best_org_score, co_applicant_confirmed,
                    [], ["verified_director_designation_with_proposal_org"])
        review_reasons.append("unsupported_director_claim")
        notes.append("Downgraded from director_or_signatory to unknown (unmatched person/org)")
        return ("unknown", None, person_score, best_org_score, co_applicant_confirmed,
                review_reasons, notes)

    if relation == "co_applicant_entity":
        if co_applicant_confirmed:
            matched_name = co_org_match or email_org_match
            return (relation, matched_name, person_score, max(co_org_score, email_org_score),
                    True, [], [])
        review_reasons.append("unconfirmed_co_applicant_entity")
        notes.append("Co-applicant not confirmed in ProposalIdentityProfile")
        return ("unknown", None, person_score, co_org_score, False, review_reasons, notes)

    if relation == "company_general":
        if primary_org_score >= org_threshold:
            return (relation, primary_org_match, person_score, primary_org_score,
                    co_applicant_confirmed, [], [])
        if co_applicant_confirmed:
            return ("co_applicant_entity", co_org_match or email_org_match, person_score,
                    max(co_org_score, email_org_score), True, [],
                    ["reclassified_to_confirmed_co_applicant"])
        if email_org_score >= org_threshold or exact_caf_email:
            return (relation, email_org_match or matched_identity_name, person_score,
                    max(email_org_score, best_org_score), co_applicant_confirmed, [],
                    ["matched_company_email_or_domain"])
        review_reasons.append("unsupported_company_claim")
        notes.append("Downgraded from company_general to unknown (unmatched organisation)")
        return ("unknown", None, person_score, best_org_score, False, review_reasons, notes)

    if relation == "project_staff":
        if best_org_score >= org_threshold or (designation and _STAFF_ROLE_RE.search(designation)):
            return (relation, best_org_match or person_match, person_score, best_org_score,
                    co_applicant_confirmed, [], [])
        review_reasons.append("unsupported_project_staff_claim")
        notes.append("Downgraded from project_staff to unknown (no org or role cue)")
        return ("unknown", None, person_score, best_org_score, False, review_reasons, notes)

    # consultant, government_officer, third_party, unknown pass through unchanged.
    return (relation, matched_identity_name if person_score >= name_threshold else None,
            person_score, best_org_score, co_applicant_confirmed, [], [])


def validate_document_contacts(
    records: Sequence[ExtractedContactRecord],
    *,
    identity_profile: ProposalIdentityProfile,
    document_id: int | None = None,
    page_texts: Mapping[int, str] | None = None,
    name_threshold: float = NAME_MATCH_THRESHOLD,
    org_threshold: float = ORG_MATCH_THRESHOLD,
) -> DocumentValidationResult:
    """Deterministically validate, associate-check, and deduplicate Phase 5 contacts.

    Never reads or compares CAF mobile/landline numbers.
    """
    result = DocumentValidationResult()
    page_text_map = page_texts or {}
    dedup: dict[tuple[int | None, str, int], ValidatedContact] = {}

    for rec in records:
        # 1. Normalise & reject malformed / dummy / non-phone contact values.
        if rec.contact_type == "mobile":
            normalised = _is_dummy_or_invalid_mobile(rec.raw_value or rec.normalised_value)
            if normalised is None:
                result.rejected.append(
                    RejectedContact(
                        document_id=document_id,
                        page_number=rec.page_number,
                        contact_type=rec.contact_type,
                        raw_value=rec.raw_value,
                        reason="invalid_or_dummy_mobile",
                    )
                )
                continue
        else:
            normalised = normalise_email(rec.raw_value or rec.normalised_value)
            if normalised is None:
                result.rejected.append(
                    RejectedContact(
                        document_id=document_id,
                        page_number=rec.page_number,
                        contact_type=rec.contact_type,
                        raw_value=rec.raw_value,
                        reason="invalid_email_format",
                    )
                )
                continue

        review_reasons: list[str] = []
        notes: list[str] = []
        if rec.needs_review and rec.review_reason:
            review_reasons.append(rec.review_reason)

        # 2. Verify source evidence (digital page text vs scanned visual evidence).
        if rec.extraction_method == "llm_text":
            source_text = page_text_map.get(rec.page_number, "")
            ev_ok, ev_reason = _verify_digital_evidence(rec.contact_type, normalised, source_text)
            if not ev_ok:
                result.rejected.append(
                    RejectedContact(
                        document_id=document_id,
                        page_number=rec.page_number,
                        contact_type=rec.contact_type,
                        raw_value=rec.raw_value,
                        reason=ev_reason or "hallucinated_not_in_page_text",
                    )
                )
                continue
            evidence_verified = True
        else:
            evidence_verified, scan_reasons = _verify_scanned_evidence(
                rec.contact_type, normalised, rec.evidence_quote, rec.readings_agree
            )
            for reason in scan_reasons:
                if reason not in review_reasons:
                    review_reasons.append(reason)

        # Preserve disagreeing 300-DPI readings explicitly without auto-selecting one.
        if rec.readings_agree is False and "initial_and_300dpi_readings_disagree" not in review_reasons:
            review_reasons.append("initial_and_300dpi_readings_disagree")

        # 3. Validate LLM-claimed relationship against ProposalIdentityProfile.
        (
            final_relation,
            matched_name,
            name_score,
            org_score,
            co_confirmed,
            rel_reasons,
            rel_notes,
        ) = _validate_relationship(
            relation=rec.relation_to_proposal,
            contact_type=rec.contact_type,
            normalised_value=normalised,
            associated_person=rec.associated_person,
            designation=rec.designation,
            associated_organisation=rec.associated_organisation,
            matched_identity_name=rec.matched_identity_name,
            profile=identity_profile,
            name_threshold=name_threshold,
            org_threshold=org_threshold,
        )
        for reason in rel_reasons:
            if reason not in review_reasons:
                review_reasons.append(reason)
        notes.extend(rel_notes)

        validated = ValidatedContact(
            document_id=document_id,
            page_number=rec.page_number,
            extraction_method=rec.extraction_method,
            document_sub_section=rec.document_sub_section,
            source_model=rec.source_model,
            raw_value=rec.raw_value,
            normalised_value=normalised,
            contact_type=rec.contact_type,
            associated_person=rec.associated_person,
            designation=rec.designation,
            associated_organisation=rec.associated_organisation,
            relation_to_proposal=final_relation,
            original_relation_to_proposal=rec.relation_to_proposal,
            matched_identity_name=matched_name,
            name_match_score=name_score,
            org_match_score=org_score,
            co_applicant_confirmed=co_confirmed,
            evidence_quote=rec.evidence_quote,
            evidence_verified=evidence_verified,
            confidence=rec.confidence,
            is_visually_ambiguous=rec.is_visually_ambiguous,
            reasoning=rec.reasoning,
            initial_reading_value=rec.initial_reading_value,
            high_dpi_reading_value=rec.high_dpi_reading_value,
            readings_agree=rec.readings_agree,
            needs_review=bool(review_reasons) or rec.needs_review,
            review_reasons=tuple(review_reasons),
            validation_notes=tuple(notes),
        )

        # 4. Deduplicate per (document_id, normalised_value, page_number).
        key = (document_id, normalised, rec.page_number)
        existing = dedup.get(key)
        if existing is None:
            dedup[key] = validated
        else:
            existing_rank = (existing.evidence_verified, existing.readings_agree is not False, existing.confidence)
            new_rank = (validated.evidence_verified, validated.readings_agree is not False, validated.confidence)
            if new_rank > existing_rank:
                result.rejected.append(
                    RejectedContact(
                        document_id=document_id,
                        page_number=existing.page_number,
                        contact_type=existing.contact_type,
                        raw_value=existing.raw_value,
                        reason="duplicate",
                    )
                )
                dedup[key] = validated
            else:
                result.rejected.append(
                    RejectedContact(
                        document_id=document_id,
                        page_number=validated.page_number,
                        contact_type=validated.contact_type,
                        raw_value=validated.raw_value,
                        reason="duplicate",
                    )
                )

    result.accepted = list(dedup.values())
    return result
