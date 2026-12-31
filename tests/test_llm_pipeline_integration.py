"""Phase 11 end-to-end integration & failure-recovery tests (100% mocked OpenAI).

Tests the full flow across Phases 1-10 without touching the live database, making real
OpenAI requests, or modifying `pipeline_service.py`.
"""
from __future__ import annotations

import asyncio
import csv
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings, get_settings
from app.core.exceptions import CaptchaTimeoutError, DocumentRetrievalError, LLMProcessingError
from app.database.base import Base
from app.database.connection import get_session
from app.main import app
from app.models import (Applicant, LLMUsageLog, Organisation, Proposal, ProposalDocument)
from app.repositories import contact_repository, document_repository, proposal_repository
from app.repositories.budget_repository import PostgresBudgetLedger
from app.repositories.cache_repository import PostgresDocumentCacheStore
from app.schemas.llm_extraction import (ExtractedContactLLM, IdentityPerson, PageExtractionResult,
                                        ProposalIdentityProfile, SealVerificationResult)
from app.services import pdf_preview_service, search_service
from app.services.caf_extraction_service import parse_caf_rows
from app.services.contact_validation_service import validate_document_contacts
from app.services.identity_service import build_identity_profile
from app.services.llm_contact_service import (DigitVerificationResult, extract_document_contacts)
from app.services.openai_client import InMemoryBudgetLedger, OpenAIClient
from app.services.page_triage_service import (AssociationCacheEntry, AssociationCacheKey,
                                              CachedAssociation, CachedContactRaw,
                                              DocumentCacheEntry, DocumentCacheKey,
                                              resolve_document_cache, triage_pdf)
from app.services.pdf_extraction_service import extract_pdf
from app.services.seal_verification_service import verify_document_seals
from app.services.validity_gate_service import evaluate_document_contacts
from scripts.scrape import export


def _settings(**overrides) -> Settings:
    base = {
        "openai_api_key": "sk-mock-only",
        "openai_model_text": "gpt-6-luna",
        "openai_model_vision": "gpt-6-luna",
        "openai_model_review": "gpt-6-luna",
        "extraction_mode": "llm",
        "seal_required_for_valid": True,
        "require_signature_with_seal": False,
        "max_llm_cost_per_proposal_usd": 1.00,
        "openai_input_cost_per_1m_usd": 0.10,
        "openai_output_cost_per_1m_usd": 0.50,
        "llm_concurrency": 3,
        "llm_max_output_tokens": 1000,
        "llm_max_retries": 0,
        "extraction_version": "v1",
        "prompt_version": "v1",
        "schema_version": "v1",
    }
    base.update(overrides)
    return Settings(**base)


def _resp(parsed, input_tokens=400, output_tokens=120, cached_tokens=None):
    details = SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens is not None else None
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=details,
        total_tokens=input_tokens + output_tokens,
    )
    return SimpleNamespace(output_parsed=parsed, usage=usage)


class FakeResponses:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        return await self.handler(**kwargs)


class FakeAsyncOpenAI:
    def __init__(self, handler):
        self.responses = FakeResponses(handler)


def _row(*cells):
    return {"cells": list(cells)}


def _build_bundle_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    # Page 1 (sec-1): digital text with valid applicant mobile, consultant mobile, hallucination target.
    doc.new_page().insert_text(
        (72, 72),
        "Ref: VS/2026/01\nDate: 11/11/2026\nTo\nThe Chairman\nSub: Application Letter\n"
        "Applicant: Dr. N. Kamaraj, Director (P&D), Valliammai Society. Mobile: 9962730900\n"
        "Co-applicant: M/s. SRM IST. Email: projects@srmist.edu.in\n"
        "EIA Consultant: Green Labs. Mobile: 9811122233\n"
        "Thanking you\nYours faithfully\nFor Valliammai Society\nAuthorized Signatory",
    )
    # Page 2 (sec-2): scanned image (for Vision + 300-DPI conflict check + signed-only policy).
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), 0)
    pix.clear_with(245)
    p2 = doc.new_page()
    p2.insert_image(p2.rect, stream=pix.tobytes("png"))
    doc.save(path)
    doc.close()
    return path


async def _make_sqlite(tmp_path: Path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'integration.db').as_posix()}"
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


async def test_end_to_end_llm_flow_persistence_cache_api_and_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "phase11-key")
    get_settings.cache_clear()
    pdf = _build_bundle_pdf(tmp_path / "bundle.pdf")
    pdf_dup = tmp_path / "bundle_copy.pdf"
    pdf_dup.write_bytes(pdf.read_bytes())

    caf = parse_caf_rows([
        _row("Project Name:", "M/s. Valliammai Society & M/s. SRM IST",
             "Single Window Number:", "SW/301579/2026"),
        _row("Proposal Number:", "SIA/TN/INFRA2/599498/2026"),
        {"heading": "2. Details of the Company/Organization/User Agency making application"},
        _row("Name of the Company/ Organization/User agency", "Valliammai Society"),
        _row("Mobile Number", "xxxxxx9999"),
        _row("Landline Number", "044-11112222"),
        _row("E-mail Address", "office@valliammai.edu.in"),
        {"heading": "Details of the person making application"},
        _row("Name", "Dr. N. Kamaraj"),
        _row("Designation", "Director (P&D)"),
        _row("Mobile Number", "xxxxxx8888"),
        _row("E-mail Address", "director@valliammai.edu.in"),
    ])

    async def route_mock(**kwargs):
        schema = kwargs["text_format"]
        user_content = kwargs["input"][0]["content"][0]["text"]
        # Guarantee CAF mobile/landline NEVER enter any LLM prompt.
        for forbidden in ("xxxxxx9999", "xxxxxx8888", "044-11112222"):
            assert forbidden not in user_content

        if schema is ProposalIdentityProfile:
            return _resp(
                ProposalIdentityProfile(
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
                    known_emails=["office@valliammai.edu.in", "director@valliammai.edu.in"],
                )
            )
        if schema is PageExtractionResult:
            if "Page number: 1" in user_content:
                return _resp(
                    PageExtractionResult(
                        page_number=1,
                        document_sub_section="sec-1",
                        contacts=[
                            # Legitimate mobile differing completely from CAF mobile xxxxxx8888/9999
                            ExtractedContactLLM(
                                raw_value="9962730900",
                                normalised_value="+919962730900",
                                contact_type="mobile",
                                associated_person="Dr. N. Kamaraj",
                                designation="Director (P&D)",
                                associated_organisation="Valliammai Society",
                                relation_to_proposal="caf_applicant",
                                matched_identity_name="Dr. N. Kamaraj",
                                evidence_quote="Dr. N. Kamaraj, Director (P&D), Valliammai Society. Mobile: 9962730900",
                                confidence=0.95,
                                reasoning="Applicant mobile printed beside name.",
                            ),
                            # Co-applicant email explicitly connected in CAF profile
                            ExtractedContactLLM(
                                raw_value="projects@srmist.edu.in",
                                normalised_value="projects@srmist.edu.in",
                                contact_type="email",
                                associated_organisation="M/s. SRM IST",
                                relation_to_proposal="co_applicant_entity",
                                matched_identity_name="M/s. SRM IST",
                                evidence_quote="Co-applicant: M/s. SRM IST. Email: projects@srmist.edu.in",
                                confidence=0.92,
                                reasoning="Co-applicant email.",
                            ),
                            # Consultant mobile -> must NOT become valid
                            ExtractedContactLLM(
                                raw_value="9811122233",
                                normalised_value="+919811122233",
                                contact_type="mobile",
                                associated_person="Green Labs",
                                relation_to_proposal="consultant",
                                evidence_quote="EIA Consultant: Green Labs. Mobile: 9811122233",
                                confidence=0.94,
                                reasoning="Consultant mobile.",
                            ),
                            # LLM hallucination -> must be rejected deterministically
                            ExtractedContactLLM(
                                raw_value="9876543299",
                                normalised_value="+919876543299",
                                contact_type="mobile",
                                associated_person="Dr. N. Kamaraj",
                                relation_to_proposal="caf_applicant",
                                evidence_quote="Invented quote 9876543299",
                                confidence=0.99,
                                reasoning="Hallucinated high confidence claim.",
                            ),
                        ],
                        has_signature_block=True,
                        has_seal_or_stamp=True,
                    )
                )
            # Page 2 (scanned, sec-2): ambiguous mobile triggers 300-DPI check
            return _resp(
                PageExtractionResult(
                    page_number=2,
                    document_sub_section="sec-2",
                    contacts=[
                        ExtractedContactLLM(
                            raw_value="9862730901",
                            normalised_value="+919862730901",
                            contact_type="mobile",
                            associated_person="Dr. N. Kamaraj",
                            associated_organisation="Valliammai Society",
                            relation_to_proposal="caf_applicant",
                            matched_identity_name="Dr. N. Kamaraj",
                            evidence_quote="N KAMRAJ Mobile No. 9862730901",
                            confidence=0.80,
                            is_visually_ambiguous=True,
                            reasoning="Blurry receipt digit.",
                        )
                    ],
                    has_signature_block=True,
                    has_seal_or_stamp=False,
                )
            )
        if schema is DigitVerificationResult:
            # Disagrees with initial reading -> must stay needs_review with BOTH preserved!
            return _resp(
                DigitVerificationResult(
                    raw_value="9962730901",
                    normalised_value="+919962730901",
                    confidence=0.97,
                    is_visually_ambiguous=False,
                    evidence_quote="N KAMRAJ Mobile No. 9962730901",
                    reasoning="300 DPI read.",
                )
            )
        if schema is SealVerificationResult:
            if "Page number: 1" in user_content:
                return _resp(
                    SealVerificationResult(
                        page_number=1,
                        document_sub_section="sec-1",
                        has_company_seal=True,
                        has_government_seal=False,
                        has_handwritten_signature=True,
                        has_digital_signature=False,
                        seal_text="Valliammai Society",
                        seal_matches_company=True,
                        signatory_name="Dr. N. Kamaraj",
                        signatory_designation="Director (P&D)",
                        signed_date="11/11/2026",
                        confidence=0.95,
                        visual_evidence="Blue round rubber stamp bottom-right.",
                    )
                )
            # Page 2 (sec-2): signed WITHOUT circular seal -> must stay needs_review
            return _resp(
                SealVerificationResult(
                    page_number=2,
                    document_sub_section="sec-2",
                    has_company_seal=False,
                    has_government_seal=False,
                    has_handwritten_signature=True,
                    has_digital_signature=False,
                    seal_matches_company=False,
                    confidence=0.91,
                    visual_evidence="Handwritten signature only, no circular stamp.",
                )
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    engine, sessions = await _make_sqlite(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(
                session, "1248679860",
                {
                    "proposal_number": "SIA/TN/INFRA2/599498/2026",
                    "single_window_number": "SW/301579/2026",
                    "organisation_name": "Valliammai Society",
                },
            )
            session.add(Applicant(proposal_id=p.id, applicant_name="Dr. N. Kamaraj", mobile_number="xxxxxx8888"))
            session.add(Organisation(proposal_id=p.id, organisation_name="Valliammai Society",
                                     mobile_number="xxxxxx9999", landline_number="044-11112222"))
            d1 = await document_repository.get_or_create(session, p.id, "Additional", "Bundle", "bundle.pdf")
            d2 = await document_repository.get_or_create(session, p.id, "Enclosures", "Bundle Copy", "bundle_copy.pdf")
            p_other = await proposal_repository.upsert(
                session, "9999999999", {"proposal_number": "SIA/TN/OTHER/1/2026"}
            )
            d_other = await document_repository.get_or_create(
                session, p_other.id, "Enclosures", "Same PDF", "bundle_copy.pdf"
            )
            pid, d1_id, d2_id, p_other_id, d_other_id = p.id, d1.id, d2.id, p_other.id, d_other.id

        settings = _settings()
        ledger = PostgresBudgetLedger(sessions)
        cache_store = PostgresDocumentCacheStore(sessions)
        fake_openai = FakeAsyncOpenAI(route_mock)
        client = OpenAIClient(settings=settings, client=fake_openai, ledger=ledger)

        # Stage 1: Identity Profile
        id_res = await build_identity_profile(caf, proposal_id=pid, client=client)
        async with sessions() as session, session.begin():
            await proposal_repository.save_identity_profile(
                session, pid,
                profile=id_res.profile.model_dump(),
                profile_hash=id_res.profile_hash,
            )

        # Stage 2: Triage
        triage = triage_pdf(pdf, document_name="Bundle", identity_profile=id_res.profile)
        assert len(triage.sub_sections) == 2

        # Stage 3: Contact Extraction
        extracted = await extract_document_contacts(
            triage=triage, identity_profile=id_res.profile, client=client,
            proposal_id=pid, document_id=d1_id,
        )
        assert extracted.status == "analyzed"

        # Stage 4: Seal Verification
        seals = await verify_document_seals(
            triage=triage, identity_profile=id_res.profile, client=client,
            proposal_id=pid, document_id=d1_id, page_flags=extracted.page_flags,
        )
        assert seals.status == "analyzed"

        # Stage 5: Deterministic Validation
        with pymupdf.open(pdf) as opened:
            page_texts = {i + 1: opened[i].get_text("text", sort=True) for i in range(opened.page_count)}
        validated = validate_document_contacts(
            extracted.contacts, identity_profile=id_res.profile,
            document_id=d1_id, page_texts=page_texts,
        )
        assert any(r.reason == "mobile_digits_not_found_in_page_text" for r in validated.rejected)

        # Stage 6: Deterministic Validity Gate
        gated = evaluate_document_contacts(
            contacts=validated.accepted, triage=triage, seal_output=seals, settings=settings,
        )
        by_val = {g.contact.normalised_value: g for g in gated}
        assert by_val["+919962730900"].decision.validity_status == "valid"
        assert by_val["projects@srmist.edu.in"].decision.validity_status == "valid"
        assert by_val["+919811122233"].decision.validity_status == "irrelevant"
        assert by_val["+919862730901"].decision.validity_status == "needs_review"
        assert by_val["+919862730901"].contact.initial_reading_value == "9862730901"
        assert by_val["+919862730901"].contact.high_dpi_reading_value == "9962730901"
        assert by_val["+919862730901"].contact.readings_agree is False

        # Phase 9: Persist results & populate Layer A/B caches
        async with sessions() as session, session.begin():
            await document_repository.update_triage_and_cache_meta(
                session, d1_id,
                file_sha256=triage.file_sha256,
                document_tier=triage.tier,
                has_pdf_sig_field=triage.has_pdf_sig_field,
                extraction_version=settings.extraction_version,
                prompt_version=settings.prompt_version,
                schema_version=settings.schema_version,
                cached_identity_profile_hash=id_res.profile_hash,
            )
            await document_repository.update_page_checkpoints(
                session, d1_id, llm_extraction_status="analyzed",
                completed_pages=extracted.completed_pages, pending_pages=[],
                seal_completed_pages=seals.completed_pages, seal_pending_pages=[],
            )
            await document_repository.replace_seal_verifications(
                session, d1_id, list(seals.page_results.values()), summary_record=seals.summary_record
            )
            await contact_repository.replace_gated_for_document(session, pid, d1_id, gated)

        doc_key = DocumentCacheKey.from_settings(triage.file_sha256, settings)
        await cache_store.put_document_entry(
            DocumentCacheEntry(
                key=doc_key, source_proposal_id=pid, source_document_id=d1_id,
                triage=triage, page_texts=page_texts,
                raw_contacts=[
                    CachedContactRaw(
                        raw_value=g.contact.raw_value,
                        normalised_value=g.contact.normalised_value,
                        contact_type=g.contact.contact_type,
                        page_number=g.contact.page_number,
                        extraction_method=g.contact.extraction_method,
                        document_sub_section=g.contact.document_sub_section,
                    )
                    for g in gated
                ],
            )
        )
        await cache_store.put_association_entry(
            AssociationCacheEntry(
                key=AssociationCacheKey(document_key=doc_key, identity_profile_hash=id_res.profile_hash),
                source_proposal_id=pid, source_document_id=d1_id,
                associations=[
                    CachedAssociation(
                        normalised_value=g.contact.normalised_value,
                        page_number=g.contact.page_number,
                        associated_person_name=g.contact.associated_person,
                        validity_status=g.decision.validity_status,
                    )
                    for g in gated
                ],
            )
        )

        # Duplicate PDF under same proposal reuses Layer A + B with ZERO new API calls.
        calls_before = len(fake_openai.responses.calls)
        dup_hit = await resolve_document_cache(
            cache_store, file_sha256=triage.file_sha256,
            target_proposal_id=pid, target_document_id=d2_id,
            settings=settings, identity_profile_hash=id_res.profile_hash,
        )
        assert dup_hit is not None and dup_hit.layer_a_hit and dup_hit.layer_b_hit
        assert dup_hit.cache_source_document_id == d1_id
        assert all(c.document_id == d2_id for c in dup_hit.contacts)
        assert len(fake_openai.responses.calls) == calls_before

        # Same PDF under DIFFERENT proposal with different profile hash -> Layer A hit ONLY!
        other_hit = await resolve_document_cache(
            cache_store, file_sha256=triage.file_sha256,
            target_proposal_id=p_other_id, target_document_id=d_other_id,
            settings=settings, identity_profile_hash="different-profile-hash",
        )
        assert other_hit is not None and other_hit.layer_a_hit and not other_hit.layer_b_hit
        assert other_hit.needs_association_rerun is True
        assert other_hit.associations == []

        # Verify zero automatic model fallback (every call used exact configured model).
        assert all(c["model"] == "gpt-6-luna" for c in fake_openai.responses.calls)
        assert await ledger.proposal_spend_usd(pid) > 0

        # Phase 10: API check
        async def override_get_session():
            async with sessions() as session:
                yield session

        app.dependency_overrides[get_session] = override_get_session
        api_client = TestClient(app)
        res = api_client.get("/api/contacts?validity_status=valid&sealed_only=true",
                             headers={"X-API-Key": "phase11-key"})
        assert res.status_code == 200
        assert sorted(x["normalised_value"] for x in res.json()) == [
            "+919962730900", "projects@srmist.edu.in"
        ]
        assert "llm_reasoning" not in res.text
        assert "xxxxxx8888" not in res.text
        assert "xxxxxx9999" not in res.text

        # Proposal not found -> 404
        assert api_client.get("/api/proposals/999999", headers={"X-API-Key": "phase11-key"}).status_code == 404

        # Phase 10: CSV export check
        export_dir = tmp_path / "export"
        total_csv, valid_csv = await export(sessions=sessions, export_dir=export_dir)
        assert total_csv == 4
        assert valid_csv == 2
        with (export_dir / "valid_contacts.csv").open(encoding="utf-8-sig", newline="") as f:
            valid_rows = list(csv.DictReader(f))
        assert {r["validity_status"] for r in valid_rows} == {"valid"}
        assert sorted(r["contact_value"] for r in valid_rows) == [
            "'+919962730900", "projects@srmist.edu.in"
        ]
        raw_valid = (export_dir / "valid_contacts.csv").read_text(encoding="utf-8-sig")
        assert "xxxxxx8888" not in raw_valid and "xxxxxx9999" not in raw_valid
        assert "044-11112222" not in raw_valid
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        await engine.dispose()


async def test_resume_from_budget_exceeded_checkpoints(tmp_path):
    pdf = tmp_path / "two_pages.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Valliammai Society page 1 Mobile: 9962730900 Email: a@valliammai.edu.in")
    doc.new_page().insert_text((72, 72), "Valliammai Society page 2 Mobile: 9962730901 Email: b@valliammai.edu.in")
    doc.save(pdf)
    doc.close()

    profile = ProposalIdentityProfile(company_names=["Valliammai Society"])
    triage = triage_pdf(pdf, document_name="Letter", identity_profile=profile)
    gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_handler(**kwargs):
        started.set()
        await gate.wait()
        return _resp(PageExtractionResult(page_number=1, contacts=[]), input_tokens=100, output_tokens=50)

    # First run: tight budget completes 1 page, leaves 1 page pending.
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI(slow_handler)
    tight_client = OpenAIClient(
        settings=_settings(max_llm_cost_per_proposal_usd=0.008, llm_max_output_tokens=10000),
        client=fake, ledger=ledger,
    )
    task = asyncio.create_task(
        extract_document_contacts(triage=triage, identity_profile=profile, client=tight_client, proposal_id=1)
    )
    await started.wait()
    await asyncio.sleep(0.05)
    gate.set()
    run1 = await task
    assert run1.status == "budget_exceeded"
    assert len(run1.completed_pages) == 1
    assert len(run1.pending_pages) == 1

    # Second run: raise budget and resume ONLY pending_pages.
    resumed_client = OpenAIClient(
        settings=_settings(max_llm_cost_per_proposal_usd=1.00, llm_max_output_tokens=1000),
        client=fake, ledger=ledger,
    )
    run2 = await extract_document_contacts(
        triage=triage, identity_profile=profile, client=resumed_client,
        proposal_id=1, resume_pending_pages=run1.pending_pages,
    )
    assert run2.status == "analyzed"
    assert run2.completed_pages == run1.pending_pages
    assert run2.pending_pages == []
    assert len(fake.responses.calls) == 2


async def test_schema_validation_failure_and_cancellation_stay_safe():
    class BadSchema(BaseModel):
        required_int: int

    # Wrong payload type from provider -> ValidationError raised, no model fallback.
    async def bad_payload(**_kwargs):
        return _resp({"required_int": "not-an-int"}, input_tokens=100, output_tokens=20)

    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI(bad_payload)
    client = OpenAIClient(settings=_settings(), client=fake, ledger=ledger)
    with pytest.raises(ValidationError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="txt",
            schema=BadSchema, proposal_id=1,
        )
    assert len(fake.responses.calls) == 1

    # Mid-flight cancellation marks reservation `uncertain` and stays counted.
    in_flight = asyncio.Event()

    async def hang(**_kwargs):
        in_flight.set()
        await asyncio.sleep(10)

    cancel_ledger = InMemoryBudgetLedger()
    cancel_client = OpenAIClient(settings=_settings(), client=FakeAsyncOpenAI(hang), ledger=cancel_ledger)
    t = asyncio.create_task(
        cancel_client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="txt",
            schema=BadSchema, proposal_id=2,
        )
    )
    await in_flight.wait()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    [entry] = cancel_ledger.entries_for_proposal(2)
    assert entry.status == "uncertain"
    assert await cancel_ledger.proposal_spend_usd(2) == pytest.approx(entry.reserved_cost_usd)


async def test_failure_modes_corrupt_pdf_non_pdf_download_captcha_timeout_and_ocr(tmp_path, monkeypatch):
    # 1. Corrupted / invalid PDF
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT A VALID PDF FILE")
    with pytest.raises(Exception):
        triage_pdf(bad_pdf, document_name="Corrupt")

    # 2. PDF download returning non-PDF bytes raises DocumentRetrievalError
    class FakeResponse:
        ok = True
        status = 200
        url = "https://example.invalid/doc"
        async def body(self):
            return b"<html>error</html>"

    class FakePage:
        async def wait_for_timeout(self, _ms): pass
        def locator(self, _sel):
            class L:
                first = property(lambda self: self)
                async def wait_for(self, **_kw): raise TimeoutError()
            return L()

    async def fake_open(_page, _entry):
        return FakeResponse()

    monkeypatch.setattr(pdf_preview_service, "open_document_preview", fake_open)
    with pytest.raises(DocumentRetrievalError):
        await pdf_preview_service.process_document_preview(
            FakePage(), SimpleNamespace(index=0), tmp_path / "dl"
        )

    # 3. Manual CAPTCHA timeout raises CaptchaTimeoutError (no automated solving)
    class AlwaysEmptyLocator:
        first = property(lambda self: self)
        async def count(self): return 0
        async def is_visible(self): return False

    class TimeoutPage:
        def locator(self, _sel): return AlwaysEmptyLocator()
        def get_by_text(self, _txt): return AlwaysEmptyLocator()
        async def wait_for_timeout(self, _ms): await asyncio.sleep(0.05)

    monkeypatch.setenv("CAPTCHA_TIMEOUT_SECONDS", "0")
    get_settings.cache_clear()
    try:
        with pytest.raises(CaptchaTimeoutError):
            await search_service.wait_for_results(TimeoutPage())
    finally:
        monkeypatch.delenv("CAPTCHA_TIMEOUT_SECONDS", raising=False)
        get_settings.cache_clear()

    # 4. OCR unavailable flags pages_needing_ocr without crashing extraction
    scanned = tmp_path / "scan_only.pdf"
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), 0)
    pix.clear_with(250)
    d = pymupdf.open()
    p = d.new_page()
    p.insert_image(p.rect, stream=pix.tobytes("png"))
    d.save(scanned)
    d.close()
    monkeypatch.setattr("app.services.pdf_extraction_service.ocr_available", lambda: False)
    text_res = extract_pdf(scanned)
    assert text_res.page_count == 1
    assert text_res.pages_needing_ocr == 1


async def test_budget_ledger_rejects_nonexistent_proposal(tmp_path):
    engine, sessions = await _make_sqlite(tmp_path)
    try:
        ledger = PostgresBudgetLedger(sessions)
        with pytest.raises(LLMProcessingError):
            await ledger.reserve(
                proposal_id=99999,
                document_id=None,
                stage="identity",
                model="gpt-6-luna",
                reserved_cost_usd=0.01,
                max_budget_usd=1.00,
            )
    finally:
        await engine.dispose()
