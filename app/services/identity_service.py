"""Stage 1: Build ProposalIdentityProfile strictly from allowlisted non-phone CAF fields.

CAF mobile numbers and landline numbers are NEVER read, passed to the LLM, or included in
the identity profile.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from app.schemas.llm_extraction import ProposalIdentityProfile
from app.services.caf_extraction_service import CafData
from app.services.openai_client import LLMResult, OpenAIClient

_ALLOWED_PROPOSAL_KEYS = (
    "proposal_number",
    "single_window_number",
    "project_name",
    "project_description",
    "project_category",
    "proposal_for",
    "sector",
    "state",
    "district",
    "submission_date",
)
_ALLOWED_ORGANISATION_KEYS = (
    "legal_status",
    "organisation_name",
    "address",
    "email",
)
_ALLOWED_APPLICANT_KEYS = (
    "applicant_name",
    "designation",
    "address",
    "email",
)
_ALLOWED_PERSON_KEYS = (
    "name",
    "designation",
    "role",
    "organisation",
    "email",
    "address",
    "source_section",
)

IDENTITY_SYSTEM_PROMPT = """\
You extract a structured ProposalIdentityProfile from allowlisted PARIVESH CAF metadata.
Rules:
1. Only use information present in the provided JSON. Do not invent names, emails, or numbers.
2. Separate primary company_names from co_applicant_entities (e.g., when a project name lists
   "M/s. Entity A & M/s. Entity B", keep the primary proponent in company_names and other named
   entities in co_applicant_entities) and parent_organisations (trusts, societies, or groups).
3. Include applicant, directors, authorised signatories, and trustees/partners in key_people
   with their designation, role_type, source_section, and verbatim evidence_quote.
4. Put only email addresses from the input into known_emails (lowercased). Never output phone
   or mobile numbers.
5. Keep proposal_number and single_window_number exactly as provided.
"""


@dataclass(frozen=True)
class IdentityBuildResult:
    profile: ProposalIdentityProfile
    profile_hash: str
    allowlisted_input: dict
    llm_result: LLMResult[ProposalIdentityProfile]


def _pick_non_empty(source: dict, allowed_keys: tuple[str, ...]) -> dict[str, str]:
    picked: dict[str, str] = {}
    for key in allowed_keys:
        value = source.get(key)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                picked[key] = stripped
    return picked


def build_allowlisted_caf_input(caf: CafData) -> dict:
    """Construct the LLM CAF payload strictly from explicitly allowed non-phone fields.

    Uses an allowlist (never a denylist). Mobile numbers, landline numbers, and any unknown
    or unparsed CAF fields are excluded by construction.
    """
    extra_proposal = caf.allowlisted_context.get("proposal", {})
    extra_org = caf.allowlisted_context.get("organisation", {})

    merged_proposal = {**extra_proposal, **caf.proposal}
    merged_org = {**extra_org, **caf.organisation}

    proposal = _pick_non_empty(merged_proposal, _ALLOWED_PROPOSAL_KEYS)
    organisation = _pick_non_empty(merged_org, _ALLOWED_ORGANISATION_KEYS)
    applicant = _pick_non_empty(caf.applicant, _ALLOWED_APPLICANT_KEYS)

    additional_people = [
        cleaned
        for person in caf.allowlisted_people
        if (cleaned := _pick_non_empty(person, _ALLOWED_PERSON_KEYS))
    ]

    payload: dict = {}
    if proposal:
        payload["proposal"] = proposal
    if organisation:
        payload["organisation"] = organisation
    if applicant:
        payload["applicant"] = applicant
    if additional_people:
        payload["additional_people"] = additional_people
    return payload


def _canonical_list(values: list[str]) -> list[str]:
    return sorted({v.strip().lower() for v in values if v and v.strip()})


def compute_identity_profile_hash(profile: ProposalIdentityProfile) -> str:
    """Deterministic SHA-256 hash of a ProposalIdentityProfile for Layer B cache scoping."""
    canonical = {
        "proposal_number": (profile.proposal_number or "").strip().upper(),
        "single_window_number": (profile.single_window_number or "").strip().upper(),
        "company_names": _canonical_list(profile.company_names),
        "co_applicant_entities": _canonical_list(profile.co_applicant_entities),
        "parent_organisations": _canonical_list(profile.parent_organisations),
        "known_emails": _canonical_list(profile.known_emails),
        "key_people": sorted(
            [
                {
                    "name": p.name.strip().lower(),
                    "designation": (p.designation or "").strip().lower(),
                    "role_type": p.role_type,
                }
                for p in profile.key_people
                if p.name and p.name.strip()
            ],
            key=lambda item: (item["name"], item["designation"], item["role_type"]),
        ),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


async def build_identity_profile(
    caf: CafData,
    *,
    proposal_id: int,
    client: OpenAIClient,
) -> IdentityBuildResult:
    """Run Stage 1 identity extraction using allowlisted non-phone CAF fields only."""
    allowlisted = build_allowlisted_caf_input(caf)
    user_text = json.dumps(allowlisted, ensure_ascii=False, sort_keys=True, indent=2)
    llm_result = await client.extract_structured_text(
        stage="identity",
        system_prompt=IDENTITY_SYSTEM_PROMPT,
        user_text=user_text,
        schema=ProposalIdentityProfile,
        proposal_id=proposal_id,
    )
    profile = llm_result.parsed
    proposal_fields = allowlisted.get("proposal", {})
    updates: dict[str, str] = {}
    if not profile.proposal_number and proposal_fields.get("proposal_number"):
        updates["proposal_number"] = proposal_fields["proposal_number"]
    if not profile.single_window_number and proposal_fields.get("single_window_number"):
        updates["single_window_number"] = proposal_fields["single_window_number"]
    if updates:
        profile = profile.model_copy(update=updates)

    profile_hash = compute_identity_profile_hash(profile)
    return IdentityBuildResult(
        profile=profile,
        profile_hash=profile_hash,
        allowlisted_input=allowlisted,
        llm_result=llm_result,
    )
