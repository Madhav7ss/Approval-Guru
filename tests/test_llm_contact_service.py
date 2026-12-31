import asyncio
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from app.core.config import Settings
from app.schemas.llm_extraction import (ExtractedContactLLM, IdentityPerson, PageExtractionResult,
                                        ProposalIdentityProfile)
from app.services.llm_contact_service import (DigitVerificationResult, extract_contacts_text_page,
                                              extract_contacts_vision_page,
                                              extract_document_contacts,
                                              serialize_identity_for_prompt)
from app.services.openai_client import InMemoryBudgetLedger, OpenAIClient
from app.services.page_triage_service import triage_pdf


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
    }
    base.update(overrides)
    return Settings(**base)


def _profile() -> ProposalIdentityProfile:
    return ProposalIdentityProfile(
        proposal_number="SIA/TN/INFRA2/599498/2026",
        single_window_number="SW/301579/2026",
        company_names=["Valliammai Society"],
        co_applicant_entities=["M/s. SRM IST"],
        parent_organisations=[],
        key_people=[
            IdentityPerson(
                name="Dr. N. Kamaraj",
                designation="Director (P&D)",
                role_type="applicant",
                source_section="Details of the person making application",
                evidence_quote="Dr. N. Kamaraj",
            )
        ],
        known_emails=["office@valliammai.edu.in"],
    )


def _make_response(parsed, input_tokens=500, output_tokens=150):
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


def _build_scanned_pdf(path: Path, page_count: int = 1) -> Path:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), 0)
    pix.clear_with(245)
    img = pix.tobytes("png")
    doc = pymupdf.open()
    for _ in range(page_count):
        page = doc.new_page()
        page.insert_image(page.rect, stream=img)
    doc.save(path)
    doc.close()
    return path


def _contact(**overrides) -> ExtractedContactLLM:
    base = {
        "raw_value": "9812345670",
        "normalised_value": "+919812345670",
        "contact_type": "mobile",
        "associated_person": "Dr. N. Kamaraj",
        "designation": "Director (P&D)",
        "associated_organisation": "Valliammai Society",
        "relation_to_proposal": "caf_applicant",
        "matched_identity_name": "Dr. N. Kamaraj",
        "evidence_quote": "Dr. N. Kamaraj Mobile: 9812345670",
        "confidence": 0.95,
        "is_visually_ambiguous": False,
        "reasoning": "Printed beside director name.",
    }
    base.update(overrides)
    return ExtractedContactLLM(**base)


async def test_digital_text_extraction():
    page_text = "Contact: Dr. N. Kamaraj Mobile: 9812345670 Email: office@valliammai.edu.in"
    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                document_sub_section="sec-1",
                contacts=[
                    _contact(),
                    _contact(
                        raw_value="office@valliammai.edu.in",
                        normalised_value="office@valliammai.edu.in",
                        contact_type="email",
                        evidence_quote="Email: office@valliammai.edu.in",
                        relation_to_proposal="company_general",
                        confidence=0.98,
                    ),
                ],
                has_signature_block=True,
                has_seal_or_stamp=False,
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    records, flags = await extract_contacts_text_page(
        page_number=1,
        page_text=page_text,
        identity_profile=_profile(),
        client=client,
        proposal_id=2,
        document_id=29,
        sub_section_id="sec-1",
    )

    assert len(records) == 2
    assert records[0].extraction_method == "llm_text"
    assert records[0].has_evidence is True
    assert records[0].needs_review is False
    assert records[0].associated_person == "Dr. N. Kamaraj"
    assert records[0].source_model == "gpt-6-luna"
    assert flags.has_signature_block is True
    assert flags.has_seal_or_stamp is False
    assert fake.responses.calls[0]["text_format"] is PageExtractionResult


async def test_scanned_vision_extraction_no_high_dpi_when_confident(tmp_path):
    pdf = _build_scanned_pdf(tmp_path / "scan.pdf")
    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                contacts=[_contact(confidence=0.95, is_visually_ambiguous=False)],
                has_signature_block=True,
                has_seal_or_stamp=True,
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    records, flags = await extract_contacts_vision_page(
        pdf_path=pdf,
        page_number=1,
        identity_profile=_profile(),
        client=client,
        proposal_id=2,
    )

    # Exactly 1 Vision call (NO extra 300-DPI call when confidence >= 0.90 and not ambiguous).
    assert len(fake.responses.calls) == 1
    assert fake.responses.calls[0]["input"][0]["content"][1]["type"] == "input_image"
    assert records[0].extraction_method == "llm_vision"
    assert records[0].high_dpi_checked is False
    assert records[0].initial_reading_value == "9812345670"
    assert records[0].high_dpi_reading_value is None
    assert records[0].needs_review is False
    assert flags.has_seal_or_stamp is True


async def test_mrc_layered_pdf_renders_and_triggers_high_dpi_disagreement():
    real_mrc = Path(r"data\documents\1248679860\29\doc-000.pdf")
    if not real_mrc.exists():
        pytest.skip("Valliammai doc-000.pdf not present locally")

    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                contacts=[
                    _contact(
                        raw_value="9862730900",
                        normalised_value="+919862730900",
                        confidence=0.82,
                        is_visually_ambiguous=True,
                        evidence_quote="N KAMRAJ Mobile No. 9862730900",
                    )
                ],
                has_signature_block=True,
                has_seal_or_stamp=False,
            )
        ),
        _make_response(
            DigitVerificationResult(
                raw_value="9962730900",
                normalised_value="+919962730900",
                confidence=0.96,
                is_visually_ambiguous=False,
                evidence_quote="N KAMRAJ Mobile No. 9962730900",
                reasoning="Second digit loop matches 9 at 300 DPI.",
            )
        ),
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    records, _ = await extract_contacts_vision_page(
        pdf_path=real_mrc,
        page_number=1,
        identity_profile=_profile(),
        client=client,
        proposal_id=2,
        document_id=29,
    )

    assert len(fake.responses.calls) == 2
    assert fake.responses.calls[1]["text_format"] is DigitVerificationResult
    rec = records[0]
    assert rec.high_dpi_checked is True
    assert rec.initial_reading_value == "9862730900"
    assert rec.high_dpi_reading_value == "9962730900"
    assert rec.readings_agree is False
    assert rec.needs_review is True
    assert rec.review_reason == "initial_and_300dpi_readings_disagree"
    # Never silently overwrite initial reading with higher-confidence 300-DPI reading!
    assert rec.raw_value == "9862730900"


async def test_high_dpi_triggered_on_visual_ambiguity_even_if_high_confidence(tmp_path):
    pdf = _build_scanned_pdf(tmp_path / "ambiguous.pdf")
    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                contacts=[_contact(raw_value="9962730900", confidence=0.95, is_visually_ambiguous=True)],
            )
        ),
        _make_response(
            DigitVerificationResult(
                raw_value="+91 99627 30900",
                normalised_value="+919962730900",
                confidence=0.98,
                evidence_quote="Mobile: 9962730900",
                reasoning="Clear at 300 DPI.",
            )
        ),
    ])
    client = OpenAIClient(settings=_settings(), client=fake)

    records, _ = await extract_contacts_vision_page(
        pdf_path=pdf, page_number=1, identity_profile=_profile(), client=client, proposal_id=2
    )
    assert len(fake.responses.calls) == 2
    assert records[0].readings_agree is True
    assert records[0].needs_review is False


@pytest.mark.parametrize(
    "relation",
    [
        "caf_applicant",
        "director_or_signatory",
        "co_applicant_entity",
        "company_general",
        "project_staff",
        "consultant",
        "government_officer",
        "third_party",
        "unknown",
    ],
)
async def test_all_relationship_categories_supported(relation):
    page_text = "Dr. N. Kamaraj Mobile: 9812345670"
    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                contacts=[_contact(relation_to_proposal=relation, evidence_quote=page_text)],
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)
    records, _ = await extract_contacts_text_page(
        page_number=1, page_text=page_text, identity_profile=_profile(),
        client=client, proposal_id=1,
    )
    assert records[0].relation_to_proposal == relation


def test_identity_prompt_never_contains_phone_fields():
    text = serialize_identity_for_prompt(_profile())
    assert "mobile" not in text.lower()
    assert "landline" not in text.lower()
    assert "phone" not in text.lower()
    assert "Valliammai Society" in text
    assert "SW/301579/2026" in text


async def test_missing_or_ungrounded_evidence_flagged_and_blank_raw_value_skipped():
    page_text = "Only project overview text with no contacts."
    fake = FakeAsyncOpenAI([
        _make_response(
            PageExtractionResult(
                page_number=1,
                contacts=[
                    _contact(raw_value="", evidence_quote=""),  # empty -> skipped
                    _contact(raw_value="9812345670", evidence_quote=""),  # missing quote
                    _contact(
                        raw_value="9812345671",
                        normalised_value="+919812345671",
                        evidence_quote="Invented quote 9812345671",
                    ),
                ],
            )
        )
    ])
    client = OpenAIClient(settings=_settings(), client=fake)
    records, _ = await extract_contacts_text_page(
        page_number=1, page_text=page_text, identity_profile=_profile(),
        client=client, proposal_id=1,
    )
    assert len(records) == 2
    assert records[0].has_evidence is False
    assert records[0].needs_review is True
    assert records[0].review_reason == "missing_evidence_quote"
    assert records[1].has_evidence is False
    assert records[1].needs_review is True
    assert records[1].review_reason == "evidence_quote_not_found_in_page_text"


async def test_budget_exceeded_preserves_completed_and_pending_pages(tmp_path):
    pdf = _build_digital_pdf(
        tmp_path / "three_pages.pdf",
        [
            "Valliammai Society Environmental Clearance proposal page 1. Contact: 9812345670 Email: a@valliammai.edu.in",
            "Valliammai Society Environmental Clearance proposal page 2. Contact: 9812345671 Email: b@valliammai.edu.in",
            "Valliammai Society Environmental Clearance proposal page 3. Contact: 9812345672 Email: c@valliammai.edu.in",
        ],
    )
    triage = triage_pdf(pdf, document_name="EDS Reply", identity_profile=_profile())
    assert triage.text_contact_candidates == [1, 2, 3]
    # Budget allows exactly 1 page request (with max_output_tokens=10000 reserving ~$0.005)
    settings = _settings(
        max_llm_cost_per_proposal_usd=0.008,
        llm_concurrency=3,
        llm_max_output_tokens=10000,
    )
    ledger = InMemoryBudgetLedger()
    gate = asyncio.Event()

    async def slow_parse(**_kwargs):
        await gate.wait()
        return _make_response(
            PageExtractionResult(page_number=1, contacts=[]),
            input_tokens=100, output_tokens=50,
        )

    fake = FakeAsyncOpenAI([slow_parse, slow_parse, slow_parse])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

    task = asyncio.create_task(
        extract_document_contacts(
            triage=triage,
            identity_profile=_profile(),
            client=client,
            proposal_id=2,
            document_id=9,
        )
    )
    await asyncio.sleep(0.05)
    gate.set()
    output = await task

    assert output.status == "budget_exceeded"
    assert len(output.completed_pages) == 1
    assert len(output.pending_pages) == 2
    assert len(fake.responses.calls) == 1
