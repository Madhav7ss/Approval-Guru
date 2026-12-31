import json
from types import SimpleNamespace

from app.core.config import Settings
from app.schemas.llm_extraction import IdentityPerson, ProposalIdentityProfile
from app.services.caf_extraction_service import CafData, parse_caf_rows
from app.services.identity_service import (build_allowlisted_caf_input, build_identity_profile,
                                          compute_identity_profile_hash)
from app.services.openai_client import OpenAIClient


def _row(*cells):
    return {"cells": list(cells)}


def _make_settings() -> Settings:
    return Settings(
        openai_api_key="sk-test-key",
        openai_model_text="gpt-6-luna",
        openai_model_vision="gpt-6-luna",
        openai_model_review="gpt-6-luna",
        extraction_mode="llm",
        max_llm_cost_per_proposal_usd=1.00,
    )


class FakeResponses:
    def __init__(self, parsed):
        self.parsed = parsed
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            input_tokens=400, output_tokens=150, input_tokens_details=None, total_tokens=550,
        )
        return SimpleNamespace(output_parsed=self.parsed, usage=usage)


class FakeAsyncOpenAI:
    def __init__(self, parsed):
        self.responses = FakeResponses(parsed)


def _sample_caf_rows() -> list[dict]:
    return [
        _row("Project Name:", "M/s. Valliammai Society & M/s. SRM IST",
             "Single Window Number:", "SW/301579/2026"),
        _row("Proposal Number:", "SIA/TN/INFRA2/599498/2026",
             "Project Category:", "B1"),
        {"heading": "1. Details of Project"},
        _row("1.1. Name of the Project", "M/s. Valliammai Society & M/s. SRM IST"),
        _row("1.2. Project Proposal For", "Expansion"),
        _row("1.4. Project ID (Single Window Number)", "SW/301579/2026"),
        _row("1.5. Description of Project", "Construct additional buildings under 8(b)"),
        {"heading": "2. Details of the Company/Organization/User Agency making application"},
        _row("2.1. Legal Status of the Company/Organization/User Agency", "Trust/NGO/Partnership"),
        _row("Name of the Company/ Organization/User agency", "Valliammai Society"),
        _row("Address", "No.3, Veerasamy Street"),
        _row("Mobile Number", "xxxxxx9900"),
        _row("Landline Number", "044-24747236"),
        _row("E-mail Address", "office@valliammai.edu.in"),
        {"heading": "Details of the person making application"},
        _row("Name", "Dr. N. Kamaraj"),
        _row("Designation", "Director"),
        _row("Mobile Number", "xxxxxx6498"),
        _row("E-mail Address", "director@valliammai.edu.in"),
        {"heading": "Authorised Signatory Details"},
        _row("Name", "Mr. Thirukumaran"),
        _row("Designation", "Trustee"),
        _row("Mobile Number", "xxxxxx7777"),
        _row("E-mail Address", "trustee@valliammai.edu.in"),
        {"heading": "Unrelated Bank Details"},
        _row("Account Mobile", "9876501234"),
    ]


def test_parse_caf_rows_extracts_sw_fallback_and_allowlisted_fields():
    caf = parse_caf_rows([
        {"heading": "1. Details of Project"},
        _row("1.1. Name of the Project", "M/s. Alpha & M/s. Beta"),
        _row("1.4. Project ID (Single Window Number)", "SW/123456/2026"),
        _row("1.5. Description of Project", "Expansion of unit"),
        {"heading": "2. Details of the Company/Organization/User Agency making application"},
        _row("2.1. Legal Status of the Company/Organization/User Agency", "Private Limited"),
        _row("Name of the Company/ Organization/User agency", "Alpha Pvt Ltd"),
        _row("Mobile Number", "xxxxxx1111"),
    ])

    assert caf.proposal["single_window_number"] == "SW/123456/2026"
    assert caf.proposal["project_name"] == "M/s. Alpha & M/s. Beta"
    assert caf.allowlisted_context["proposal"]["project_description"] == "Expansion of unit"
    assert caf.allowlisted_context["organisation"]["legal_status"] == "Private Limited"
    # Existing DB-mapped dict keeps only compatible columns (no extra ORM noise).
    assert "project_description" not in caf.proposal
    assert "legal_status" not in caf.organisation


def test_build_allowlisted_caf_input_excludes_all_phone_and_unknown_fields():
    caf = parse_caf_rows(_sample_caf_rows())
    caf.proposal["unexpected_mobile"] = "9812345670"
    caf.organisation["phone"] = "04412345678"
    caf.applicant["raw_note"] = "secret 9999988888"

    payload = build_allowlisted_caf_input(caf)
    serialised = json.dumps(payload).lower()

    assert payload["proposal"]["single_window_number"] == "SW/301579/2026"
    assert payload["proposal"]["proposal_number"] == "SIA/TN/INFRA2/599498/2026"
    assert payload["organisation"]["legal_status"] == "Trust/NGO/Partnership"
    assert payload["organisation"]["email"] == "office@valliammai.edu.in"
    assert payload["applicant"]["applicant_name"] == "Dr. N. Kamaraj"
    assert payload["additional_people"][0]["name"] == "Mr. Thirukumaran"
    assert "mobile" not in serialised
    assert "landline" not in serialised
    assert "phone" not in serialised
    for forbidden in ("9900", "6498", "7777", "9876501234", "9812345670", "9999988888", "044-24747236"):
        assert forbidden not in serialised


async def test_build_identity_profile_uses_responses_api_and_never_sends_caf_mobiles():
    caf = parse_caf_rows(_sample_caf_rows())
    mock_profile = ProposalIdentityProfile(
        proposal_number=None,  # verify deterministic fallback fills this from allowlisted input
        single_window_number=None,
        company_names=["Valliammai Society"],
        co_applicant_entities=["M/s. SRM IST"],
        parent_organisations=[],
        key_people=[
            IdentityPerson(
                name="Dr. N. Kamaraj",
                designation="Director",
                role_type="applicant",
                source_section="Details of the person making application",
                evidence_quote="Dr. N. Kamaraj, Director",
            ),
            IdentityPerson(
                name="Mr. Thirukumaran",
                designation="Trustee",
                role_type="authorised_signatory",
                source_section="Authorised Signatory Details",
                evidence_quote="Mr. Thirukumaran, Trustee",
            ),
        ],
        known_emails=["office@valliammai.edu.in", "director@valliammai.edu.in"],
        source_evidence=["1.1. Name of the Project: M/s. Valliammai Society & M/s. SRM IST"],
    )
    fake = FakeAsyncOpenAI(mock_profile)
    client = OpenAIClient(settings=_make_settings(), client=fake)

    result = await build_identity_profile(caf, proposal_id=2, client=client)

    assert len(fake.responses.calls) == 1
    call = fake.responses.calls[0]
    assert call["text_format"] is ProposalIdentityProfile
    sent_text = call["input"][0]["content"][0]["text"]
    for forbidden in ("xxxxxx9900", "xxxxxx6498", "xxxxxx7777", "044-24747236", "9876501234"):
        assert forbidden not in sent_text

    assert result.profile.proposal_number == "SIA/TN/INFRA2/599498/2026"
    assert result.profile.single_window_number == "SW/301579/2026"
    assert result.profile.co_applicant_entities == ["M/s. SRM IST"]
    assert len(result.profile.key_people) == 2
    assert len(result.profile_hash) == 64


def test_compute_identity_profile_hash_is_order_and_case_stable():
    p1 = ProposalIdentityProfile(
        proposal_number="sia/tn/1",
        single_window_number="sw/1",
        company_names=["Valliammai Society", "Acme"],
        co_applicant_entities=["M/s. SRM IST"],
        known_emails=["A@Example.IN", "b@example.in"],
        key_people=[
            IdentityPerson(name="Dr. B", designation="Director", role_type="director",
                           source_section="s1", evidence_quote="q1"),
            IdentityPerson(name="Dr. A", designation="Trustee", role_type="trustee_or_partner",
                           source_section="s2", evidence_quote="q2"),
        ],
    )
    p2 = ProposalIdentityProfile(
        proposal_number="SIA/TN/1",
        single_window_number="SW/1",
        company_names=["acme", "valliammai society"],
        co_applicant_entities=["m/s. srm ist"],
        known_emails=["b@example.in", "a@example.in"],
        key_people=[
            IdentityPerson(name="dr. a", designation="trustee", role_type="trustee_or_partner",
                           source_section="different", evidence_quote="different"),
            IdentityPerson(name="dr. b", designation="director", role_type="director",
                           source_section="different", evidence_quote="different"),
        ],
    )
    assert compute_identity_profile_hash(p1) == compute_identity_profile_hash(p2)

    p3 = p2.model_copy(update={"co_applicant_entities": ["Other Entity"]})
    assert compute_identity_profile_hash(p1) != compute_identity_profile_hash(p3)


def test_build_allowlisted_caf_input_handles_minimal_caf():
    caf = CafData(proposal={"proposal_number": "P1"}, organisation={}, applicant={})
    assert build_allowlisted_caf_input(caf) == {"proposal": {"proposal_number": "P1"}}
