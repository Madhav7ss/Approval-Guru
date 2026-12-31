"""Shared Pydantic Structured Output schemas for the LLM extraction pipeline.

Covers Stage 1 (Proposal Identity Profile), Stage 3 (Contact Extraction & Matching),
and Stage 4 (Seal & Signature Verification). None of these schemas accept CAF mobile
numbers as matching inputs.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RelationType = Literal[
    "caf_applicant",
    "director_or_signatory",
    "co_applicant_entity",
    "company_general",
    "project_staff",
    "consultant",
    "government_officer",
    "third_party",
    "unknown",
]

IdentityRoleType = Literal[
    "applicant",
    "director",
    "authorised_signatory",
    "trustee_or_partner",
    "other",
]


class IdentityPerson(BaseModel):
    name: str
    designation: str | None = None
    role_type: IdentityRoleType
    source_section: str
    evidence_quote: str


class ProposalIdentityProfile(BaseModel):
    """Structured non-phone identity profile derived strictly from allowlisted CAF fields."""

    proposal_number: str | None = None
    single_window_number: str | None = None
    company_names: list[str] = Field(default_factory=list)
    co_applicant_entities: list[str] = Field(default_factory=list)
    parent_organisations: list[str] = Field(default_factory=list)
    key_people: list[IdentityPerson] = Field(default_factory=list)
    known_emails: list[str] = Field(default_factory=list)
    source_evidence: list[str] = Field(default_factory=list)


class ExtractedContactLLM(BaseModel):
    raw_value: str
    normalised_value: str
    contact_type: Literal["mobile", "email"]
    associated_person: str | None = None
    designation: str | None = None
    associated_organisation: str | None = None
    relation_to_proposal: RelationType
    matched_identity_name: str | None = None
    evidence_quote: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_visually_ambiguous: bool = False
    reasoning: str


class PageExtractionResult(BaseModel):
    page_number: int
    document_sub_section: str | None = None
    contacts: list[ExtractedContactLLM] = Field(default_factory=list)
    has_signature_block: bool = False
    has_seal_or_stamp: bool = False
    needs_high_res_seal_check: bool = False


class SealVerificationResult(BaseModel):
    page_number: int
    document_sub_section: str | None = None
    has_company_seal: bool
    has_government_seal: bool
    has_handwritten_signature: bool
    has_digital_signature: bool  # visual appearance only; not cryptographic authenticity
    seal_text: str | None = None
    seal_matches_company: bool
    signatory_name: str | None = None
    signatory_designation: str | None = None
    signed_date: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    visual_evidence: str
