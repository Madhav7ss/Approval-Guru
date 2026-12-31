import asyncio
from pathlib import Path
from types import SimpleNamespace

import pymupdf

from app.core.config import Settings
from app.schemas.llm_extraction import IdentityPerson, ProposalIdentityProfile, SealVerificationResult
from app.services.openai_client import InMemoryBudgetLedger, OpenAIClient
from app.services.page_triage_service import triage_pdf
from app.services.seal_verification_service import (CRYPTO_DISCLAIMER, resolve_seal_for_contact,
                                                    verify_document_seals, verify_seal_on_page)


def _settings(**overrides) -> Settings:
    base = {
        "openai_api_key": "sk-test-key",
        "openai_model_text": "gpt-6-luna",
        "openai_model_vision": "gpt-6-luna",
        "openai_model_review": "gpt-6-luna",
        "extraction_mode": "llm",
        "max_llm_cost_per_proposal_usd": 1.00,
        "openai_input_cost_per_1m_usd": 0.10,
        "openai_output_cost_per_1m_usd": 0.50,
        "llm_concurrency": 3,
        "llm_max_output_tokens": 1000,
        "llm_max_retries": 0,
        "max_vision_pages_per_doc": 15,
    }
    base.update(overrides)
    return Settings(**base)


def _profile() -> ProposalIdentityProfile:
    return ProposalIdentityProfile(
        proposal_number="SIA/TN/INFRA2/599498/2026",
        single_window_number="SW/301579/2026",
        company_names=["Valliammai Society"],
        co_applicant_entities=["M/s. SRM IST"],
        key_people=[
            IdentityPerson(
                name="Dr. N. Kamaraj",
                designation="Director (P&D)",
                role_type="applicant",
                source_section="CAF",
                evidence_quote="Dr. N. Kamaraj",
            )
        ],
    )


def _make_response(parsed, input_tokens=600, output_tokens=150):
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=None,
        total_tokens=input_tokens + output_tokens,
    )
    return SimpleNamespace(output_parsed=parsed, usage=usage)


class FakeResponses:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if callable(outcome):
            return await outcome(**kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeAsyncOpenAI:
    def __init__(self, outcomes):
        self.responses = FakeResponses(outcomes)


def _build_digital_pdf(path: Path, texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in texts:
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def _seal_result(**overrides) -> SealVerificationResult:
    base = {
        "page_number": 1,
        "document_sub_section": "sec-1",
        "has_company_seal": False,
        "has_government_seal": False,
        "has_handwritten_signature": False,
        "has_digital_signature": False,
        "seal_text": None,
        "seal_matches_company": False,
        "signatory_name": None,
        "signatory_designation": None,
        "signed_date": None,
        "confidence": 0.94,
        "visual_evidence": "Clear page bottom inspection.",
    }
    base.update(overrides)
    return SealVerificationResult(**base)


async def test_company_seal_and_signatory_detection(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "letter.pdf", ["For Valliammai Society. Authorized Signatory." * 3])
    fake = FakeAsyncOpenAI([
        _make_response(
            _seal_result(
                has_company_seal=True,
                has_handwritten_signature=True,
                seal_text="M/s. Valliammai Society, Chennai",
                seal_matches_company=True,
                signatory_name="Dr. N. Kamaraj",
                signatory_designation="Director (P&D)",
                signed_date="11.11.2026",
                visual_evidence="Blue circular rubber stamp at bottom-right.",
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    record = await verify_seal_on_page(
        pdf_path=pdf,
        page_number=1,
        identity_profile=_profile(),
        client=client,
        proposal_id=2,
        document_id=29,
        sub_section_id="sec-1",
    )

    assert record.has_any_seal is True
    assert record.has_any_signature is True
    assert record.org_match_verified is True
    assert record.matched_organisation == "Valliammai Society"
    assert record.result.signatory_name == "Dr. N. Kamaraj"
    assert record.result.signatory_designation == "Director (P&D)"
    assert record.result.signed_date == "11.11.2026"
    assert record.result.seal_text == "M/s. Valliammai Society, Chennai"
    assert record.disclaimer == CRYPTO_DISCLAIMER
    assert fake.responses.calls[0]["text_format"] is SealVerificationResult
    assert fake.responses.calls[0]["input"][0]["content"][1]["type"] == "input_image"


async def test_government_seal_and_digital_signature_appearance(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "noc.pdf", ["No Objection Certificate issued by SEIAA Tamil Nadu." * 3])
    fake = FakeAsyncOpenAI([
        _make_response(
            _seal_result(
                has_government_seal=True,
                has_digital_signature=True,
                seal_text="SEIAA Tamil Nadu",
                visual_evidence="Government emblem stamp and visible green tick DSC appearance.",
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    record = await verify_seal_on_page(
        pdf_path=pdf, page_number=1, identity_profile=_profile(), client=client, proposal_id=2
    )

    assert record.result.has_government_seal is True
    assert record.result.has_digital_signature is True
    assert record.has_any_seal is True
    assert "cryptographic" in record.disclaimer.lower()


async def test_seal_on_page_2_applies_to_contact_on_page_1_same_subsection(tmp_path):
    pdf = _build_digital_pdf(
        tmp_path / "two_page_letter.pdf",
        [
            "Ref: VS/2026/01\nDate: 11/11/2026\nTo\nThe Chairman\nSub: Application details\n"
            "Contact Person: Dr. N. Kamaraj Mobile: 9962730900 for project correspondence.",
            "Continuing the same letter with annexure details and project capacity notes.\n"
            "Thanking you\nYours faithfully\nFor Valliammai Society\nAuthorized Signatory",
        ],
    )
    triage = triage_pdf(pdf, document_name="Covering Letter", identity_profile=_profile())
    assert len(triage.sub_sections) == 1
    fake = FakeAsyncOpenAI([
        _make_response(_seal_result(page_number=1, has_company_seal=False)),
        _make_response(
            _seal_result(
                page_number=2,
                has_company_seal=True,
                has_handwritten_signature=True,
                seal_text="Valliammai Society",
                seal_matches_company=True,
            )
        ),
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    seal_output = await verify_document_seals(
        triage=triage, identity_profile=_profile(), client=client, proposal_id=2, document_id=10
    )
    lookup = resolve_seal_for_contact(
        contact_page=1,
        contact_sub_section_id="sec-1",
        triage=triage,
        seal_output=seal_output,
    )
    assert lookup.scope_status == "sealed"
    assert lookup.seal_record is not None
    assert lookup.seal_record.page_number == 2


async def test_seal_isolated_across_unrelated_subsections(tmp_path):
    pdf = _build_digital_pdf(
        tmp_path / "bundle.pdf",
        [
            "Ref: L1/01\nDate: 01/01/2026\nTo\nThe Officer\nSub: Unsigned Letter One\n"
            "Contact: 9812345670\nYours faithfully\nFor Some Sender",
            "Ref: L2/02\nDate: 02/01/2026\nTo\nThe Chairman\nSub: Sealed Letter Two\n"
            "Contact: 9812345671\nYours faithfully\nFor Valliammai Society\nAuthorized Signatory",
        ],
    )
    triage = triage_pdf(pdf, document_name="Bundle", identity_profile=_profile())
    assert len(triage.sub_sections) == 2
    fake = FakeAsyncOpenAI([
        # sec-1 (page 1): NO seal, NO signature
        _make_response(_seal_result(page_number=1, document_sub_section="sec-1")),
        # sec-2 (page 2): HAS company seal
        _make_response(
            _seal_result(
                page_number=2,
                document_sub_section="sec-2",
                has_company_seal=True,
                seal_text="Valliammai Society",
                seal_matches_company=True,
            )
        ),
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    seal_output = await verify_document_seals(
        triage=triage, identity_profile=_profile(), client=client, proposal_id=2, document_id=11
    )
    sec1_lookup = resolve_seal_for_contact(
        contact_page=1, contact_sub_section_id="sec-1", triage=triage, seal_output=seal_output
    )
    sec2_lookup = resolve_seal_for_contact(
        contact_page=2, contact_sub_section_id="sec-2", triage=triage, seal_output=seal_output
    )
    assert sec1_lookup.scope_status == "no_seal"
    assert sec2_lookup.scope_status == "sealed"
    assert sec2_lookup.seal_record.page_number == 2


async def test_uncertain_subsection_boundary_returns_needs_review(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "single.pdf", ["A plain document page with enough text." * 3])
    triage = triage_pdf(pdf, document_name="Doc")
    fake = FakeAsyncOpenAI([_make_response(_seal_result(page_number=1, has_company_seal=True))])
    client = OpenAIClient(settings=_settings(), client=fake)
    seal_output = await verify_document_seals(
        triage=triage, identity_profile=_profile(), client=client, proposal_id=1
    )

    lookup = resolve_seal_for_contact(
        contact_page=1, contact_sub_section_id=None, triage=triage, seal_output=seal_output
    )
    assert lookup.scope_status == "needs_review"
    assert "uncertain_subsection_boundary" in lookup.notes


async def test_pdf_sig_field_is_hint_only(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "hint.pdf", ["Plain document text with no visual seal." * 3])
    triage = triage_pdf(pdf, document_name="Doc")
    triage_with_hint = type(triage)(**{**triage.__dict__, "has_pdf_sig_field": True})
    fake = FakeAsyncOpenAI([
        _make_response(
            _seal_result(
                page_number=1,
                has_company_seal=False,
                has_government_seal=False,
                has_handwritten_signature=False,
                has_digital_signature=False,
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)
    seal_output = await verify_document_seals(
        triage=triage_with_hint, identity_profile=_profile(), client=client, proposal_id=1
    )

    lookup = resolve_seal_for_contact(
        contact_page=1, contact_sub_section_id="sec-1",
        triage=triage_with_hint, seal_output=seal_output,
    )
    assert lookup.has_pdf_sig_field_hint is True
    assert lookup.scope_status == "no_seal"
    assert "pdf_sig_field_present_hint_only" in lookup.notes


async def test_signed_without_seal_reports_signed_only(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "signed.pdf", ["For Valliammai Society Authorized Signatory." * 3])
    triage = triage_pdf(pdf, document_name="Cover Letter")
    fake = FakeAsyncOpenAI([
        _make_response(
            _seal_result(
                page_number=1,
                has_company_seal=False,
                has_government_seal=False,
                has_handwritten_signature=True,
                signatory_name="Dr. N. Kamaraj",
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)
    seal_output = await verify_document_seals(
        triage=triage, identity_profile=_profile(), client=client, proposal_id=2
    )
    lookup = resolve_seal_for_contact(
        contact_page=1, contact_sub_section_id="sec-1", triage=triage, seal_output=seal_output
    )
    assert lookup.scope_status == "signed_only"
    assert "signed_without_circular_or_govt_seal" in lookup.notes


async def test_budget_exhaustion_preserves_completed_and_pending_seal_pages(tmp_path):
    pdf = _build_digital_pdf(
        tmp_path / "multi_sig.pdf",
        [
            "Page 1 with signature cue: Authorized Signatory for Valliammai Society." * 2,
            "Page 2 with signature cue: Authorized Signatory for Valliammai Society." * 2,
            "Page 3 with signature cue: Authorized Signatory for Valliammai Society." * 2,
        ],
    )
    triage = triage_pdf(pdf, document_name="Multi", identity_profile=_profile())
    settings = _settings(
        max_llm_cost_per_proposal_usd=0.008,
        llm_concurrency=3,
        llm_max_output_tokens=10000,
    )
    ledger = InMemoryBudgetLedger()
    first_started = asyncio.Event()
    gate = asyncio.Event()

    async def slow_parse(**_kwargs):
        first_started.set()
        await gate.wait()
        return _make_response(_seal_result(page_number=1, has_company_seal=True), input_tokens=100, output_tokens=50)

    fake = FakeAsyncOpenAI([slow_parse, slow_parse, slow_parse])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

    task = asyncio.create_task(
        verify_document_seals(
            triage=triage, identity_profile=_profile(), client=client, proposal_id=3, document_id=4
        )
    )
    await first_started.wait()
    await asyncio.sleep(0.25)
    gate.set()
    seal_output = await task

    assert seal_output.status == "budget_exceeded"
    assert len(seal_output.completed_pages) == 1
    assert len(seal_output.pending_pages) == 2
    assert len(fake.responses.calls) == 1
