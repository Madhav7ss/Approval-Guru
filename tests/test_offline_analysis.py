"""Mocked unit & integration tests for Phase 12 offline analysis service and CLI."""
from __future__ import annotations

import asyncio
import csv
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.database.base import Base
from app.models import (Applicant, ContactAssociation, DocumentSealVerification,
                        ExtractedContact, Organisation, Proposal, ProposalDocument)
from app.repositories import document_repository, proposal_repository
from app.repositories.budget_repository import PostgresBudgetLedger
from app.repositories.cache_repository import PostgresDocumentCacheStore
from app.schemas.llm_extraction import (ExtractedContactLLM, IdentityPerson, PageExtractionResult,
                                        ProposalIdentityProfile, SealVerificationResult)
from app.services.offline_analysis_service import (analyze_proposal, dry_run_proposal,
                                                   format_analysis_report, format_dry_run_report)
from app.services.openai_client import OpenAIClient
from scripts.scrape import build_parser, run_analyze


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
        "max_vision_pages_per_doc": 15,
        "openai_input_cost_per_1m_usd": 0.10,
        "openai_output_cost_per_1m_usd": 0.50,
        "llm_concurrency": 3,
        "llm_max_output_tokens": 1000,
        "llm_max_retries": 0,
        "stop_when_applicant_verified": False,
        "extraction_version": "v1",
        "prompt_version": "v1",
        "schema_version": "v1",
    }
    base.update(overrides)
    return Settings(**base)


def _resp(parsed, input_tokens=300, output_tokens=80):
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=None,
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


async def _make_sqlite(tmp_path: Path, name: str = "offline.db"):
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / name).as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def _write_letter_pdf(path: Path, body: str) -> Path:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), body)
    doc.save(path)
    doc.close()
    return path


def _write_two_page_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    doc.new_page().insert_text(
        (72, 72),
        "Ref: VS/2026/01\nDate: 11/11/2026\nValliammai Society page 1\n"
        "Dr. N. Kamaraj Director Mobile: 9962730900 Email: office@valliammai.edu.in\n"
        "Thanking you\nAuthorized Signatory",
    )
    doc.new_page().insert_text(
        (72, 72),
        "Ref: VS/2026/02\nDate: 12/11/2026\nValliammai Society page 2\n"
        "Project Office Contact Mobile: 9962730901 Email: project@valliammai.edu.in\n"
        "Thanking you\nAuthorized Signatory",
    )
    doc.save(path)
    doc.close()
    return path


async def test_dry_run_works_on_revision_0002_schema_without_api_key(tmp_path):
    """Dry-run must succeed on revision-0002 tables with zero 0003 columns and no API key."""
    pdf1 = _write_letter_pdf(
        tmp_path / "auth.pdf",
        "Authorization Letter Valliammai Society Mobile: 9962730900 Email: office@valliammai.edu.in "
        "Authorized Signatory company seal",
    )
    pdf_dup = tmp_path / "auth_copy.pdf"
    pdf_dup.write_bytes(pdf1.read_bytes())

    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'rev0002.db').as_posix()}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE proposals (
                    id INTEGER PRIMARY KEY,
                    portal_proposal_id VARCHAR(40) UNIQUE,
                    proposal_number VARCHAR(120) UNIQUE,
                    single_window_number VARCHAR(120),
                    project_name TEXT,
                    organisation_name VARCHAR(500),
                    state VARCHAR(100),
                    district VARCHAR(100),
                    sector VARCHAR(100),
                    issuing_authority VARCHAR(50),
                    proposal_status VARCHAR(200),
                    submission_date VARCHAR(20),
                    detail_url TEXT,
                    processing_status VARCHAR(30),
                    error_message TEXT
                )
            """))
            await conn.execute(text("""
                CREATE TABLE applicants (
                    id INTEGER PRIMARY KEY,
                    proposal_id INTEGER UNIQUE,
                    applicant_name VARCHAR(300),
                    designation VARCHAR(200),
                    mobile_number VARCHAR(30),
                    email VARCHAR(320),
                    address TEXT
                )
            """))
            await conn.execute(text("""
                CREATE TABLE organisations (
                    id INTEGER PRIMARY KEY,
                    proposal_id INTEGER UNIQUE,
                    organisation_name VARCHAR(500),
                    address TEXT,
                    email VARCHAR(320),
                    mobile_number VARCHAR(30),
                    landline_number VARCHAR(30)
                )
            """))
            await conn.execute(text("""
                CREATE TABLE proposal_documents (
                    id INTEGER PRIMARY KEY,
                    proposal_id INTEGER,
                    section VARCHAR(60),
                    document_name VARCHAR(500),
                    file_name VARCHAR(300),
                    document_type VARCHAR(20),
                    file_path TEXT,
                    page_count INTEGER
                )
            """))
            await conn.execute(text("""
                INSERT INTO proposals (id, portal_proposal_id, proposal_number, single_window_number,
                    project_name, organisation_name, state, sector)
                VALUES (2, '1248679860', 'SIA/TN/INFRA2/599498/2026', 'SW/301579/2026',
                    'M/s. Valliammai Society & M/s. SRM IST', 'Valliammai Society', 'TAMIL NADU', 'INFRA2')
            """))
            await conn.execute(text("""
                INSERT INTO applicants (id, proposal_id, applicant_name, designation, mobile_number, email)
                VALUES (1, 2, 'Dr. N. Kamaraj', 'Director (P&D)', 'xxxxxx8888', 'director@valliammai.edu.in')
            """))
            await conn.execute(text("""
                INSERT INTO organisations (id, proposal_id, organisation_name, email, mobile_number, landline_number)
                VALUES (1, 2, 'Valliammai Society', 'office@valliammai.edu.in', 'xxxxxx9999', '044-12345678')
            """))
            await conn.execute(
                text(
                    "INSERT INTO proposal_documents (id, proposal_id, section, document_name, file_name, "
                    "document_type, file_path, page_count) VALUES "
                    "(10, 2, 'Additional', 'Authorization Letter', 'auth.pdf', 'pdf', :p1, 1), "
                    "(11, 2, 'Additional', 'Authorization Copy', 'auth_copy.pdf', 'pdf', :p2, 1), "
                    "(12, 2, 'Additional', 'Site Boundary', 'site.kml', 'kml', NULL, NULL), "
                    "(13, 2, 'Additional', 'Missing PDF', 'gone.pdf', 'pdf', :p3, 1)"
                ),
                {"p1": str(pdf1), "p2": str(pdf_dup), "p3": str(tmp_path / "missing.pdf")},
            )

        no_key_settings = _settings(openai_api_key="")
        report = await dry_run_proposal(sessions, 2, settings=no_key_settings)
        assert report.total_pdfs == 2
        assert report.duplicate_pdfs == 1
        assert report.non_pdf_skipped == 1
        assert report.missing_files == 1
        assert report.total_text_candidates == 1
        assert report.total_seal_candidates == 1
        assert report.total_estimated_upper_bound_usd > 0
        assert report.fits_within_budget is True

        rendered = format_dry_run_report(report)
        assert "SW/301579/2026" in rendered
        assert "duplicate_in_proposal" in rendered
        # Zero PII / CAF phone leakage in CLI report.
        for forbidden in ("xxxxxx8888", "xxxxxx9999", "044-12345678", "9962730900", "office@valliammai.edu.in"):
            assert forbidden not in rendered
    finally:
        await engine.dispose()


async def test_analyze_proposal_tier_order_cache_reuse_idempotency_and_isolation(tmp_path):
    pdf_t3 = _write_letter_pdf(
        tmp_path / "compliance.pdf",
        "EC Compliance bundle Valliammai Society Mobile: 9962730905 Email: comp@valliammai.edu.in "
        "Authorized Signatory company seal",
    )
    pdf_t1 = _write_letter_pdf(
        tmp_path / "auth.pdf",
        "Authorization Letter Valliammai Society Dr. N. Kamaraj Director Mobile: 9962730900 "
        "Authorized Signatory company seal",
    )
    pdf_t1_dup = tmp_path / "auth_dup.pdf"
    pdf_t1_dup.write_bytes(pdf_t1.read_bytes())

    call_order: list[str] = []

    async def handler(**kwargs):
        schema = kwargs["text_format"]
        prompt = kwargs["input"][0]["content"][0]["text"]
        for forbidden in ("xxxxxx8888", "xxxxxx9999", "044-55556666"):
            assert forbidden not in prompt

        if schema is ProposalIdentityProfile:
            if "OtherOrg" in prompt:
                return _resp(
                    ProposalIdentityProfile(
                        proposal_number="SIA/TN/OTHER/2/2026",
                        company_names=["OtherOrg Pvt Ltd"],
                    )
                )
            return _resp(
                ProposalIdentityProfile(
                    proposal_number="SIA/TN/INFRA2/599498/2026",
                    single_window_number="SW/301579/2026",
                    company_names=["Valliammai Society"],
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
            )
        if schema is PageExtractionResult:
            if "9962730900" in prompt:
                call_order.append("tier1_auth")
                return _resp(
                    PageExtractionResult(
                        page_number=1,
                        document_sub_section="sec-1",
                        contacts=[
                            ExtractedContactLLM(
                                raw_value="9962730900",
                                normalised_value="+919962730900",
                                contact_type="mobile",
                                associated_person="Dr. N. Kamaraj",
                                designation="Director (P&D)",
                                associated_organisation="Valliammai Society",
                                relation_to_proposal="caf_applicant",
                                matched_identity_name="Dr. N. Kamaraj",
                                evidence_quote="Dr. N. Kamaraj Director Mobile: 9962730900",
                                confidence=0.96,
                                reasoning="Applicant mobile.",
                            )
                        ],
                        has_signature_block=True,
                        has_seal_or_stamp=True,
                    )
                )
            call_order.append("tier3_compliance")
            return _resp(
                PageExtractionResult(
                    page_number=1,
                    document_sub_section="sec-1",
                    contacts=[
                        ExtractedContactLLM(
                            raw_value="9962730905",
                            normalised_value="+919962730905",
                            contact_type="mobile",
                            associated_organisation="Valliammai Society",
                            relation_to_proposal="company_general",
                            evidence_quote="Valliammai Society Mobile: 9962730905",
                            confidence=0.90,
                            reasoning="Company mobile.",
                        )
                    ],
                    has_signature_block=True,
                    has_seal_or_stamp=True,
                )
            )
        if schema is SealVerificationResult:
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
                    confidence=0.95,
                    visual_evidence="Blue circular rubber stamp bottom-right.",
                )
            )
        raise AssertionError(f"Unexpected schema {schema}")

    engine, sessions = await _make_sqlite(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p1 = await proposal_repository.upsert(
                session, "1248679860",
                {
                    "proposal_number": "SIA/TN/INFRA2/599498/2026",
                    "single_window_number": "SW/301579/2026",
                    "organisation_name": "Valliammai Society",
                },
            )
            session.add(Applicant(proposal_id=p1.id, applicant_name="Dr. N. Kamaraj", mobile_number="xxxxxx8888"))
            session.add(Organisation(proposal_id=p1.id, organisation_name="Valliammai Society",
                                     mobile_number="xxxxxx9999", landline_number="044-55556666"))
            # Intentionally insert Tier 3 BEFORE Tier 1 to prove tier-priority sorting.
            d_t3 = await document_repository.get_or_create(session, p1.id, "Additional", "EC Compliance", "compliance.pdf")
            d_t3.document_type = "pdf"
            d_t3.file_path = str(pdf_t3)
            d_t1 = await document_repository.get_or_create(session, p1.id, "Additional", "Authorization Letter", "auth.pdf")
            d_t1.document_type = "pdf"
            d_t1.file_path = str(pdf_t1)
            d_dup = await document_repository.get_or_create(session, p1.id, "Enclosures", "Authorization Duplicate", "auth_dup.pdf")
            d_dup.document_type = "pdf"
            d_dup.file_path = str(pdf_t1_dup)

            # Second proposal with SAME PDF but different organisation (different profile hash).
            p2 = await proposal_repository.upsert(
                session, "9999999999",
                {"proposal_number": "SIA/TN/OTHER/2/2026", "organisation_name": "OtherOrg Pvt Ltd"},
            )
            session.add(Organisation(proposal_id=p2.id, organisation_name="OtherOrg Pvt Ltd"))
            d_p2 = await document_repository.get_or_create(session, p2.id, "Additional", "Auth Copy", "auth_dup.pdf")
            d_p2.document_type = "pdf"
            d_p2.file_path = str(pdf_t1_dup)
            p1_id, p2_id, d_t1_id, d_dup_id, d_p2_id = p1.id, p2.id, d_t1.id, d_dup.id, d_p2.id

        settings = _settings()
        fake = FakeAsyncOpenAI(handler)
        ledger = PostgresBudgetLedger(sessions)
        cache = PostgresDocumentCacheStore(sessions)
        client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

        r1 = await analyze_proposal(sessions, p1_id, settings=settings, client=client, ledger=ledger, cache_store=cache)
        assert r1.processing_status == "completed"
        assert call_order == ["tier1_auth", "tier3_compliance"]
        assert r1.cache_hits_layer_a_and_b == 1
        assert r1.validity_counts["valid"] == 3  # auth, auth_dup, compliance
        assert r1.effective_spend_usd > 0
        assert r1.input_tokens > 0

        # Report text must contain zero raw phone numbers or emails.
        summary_text = format_analysis_report(r1)
        for forbidden in ("9962730900", "9962730905", "xxxxxx8888", "xxxxxx9999"):
            assert forbidden not in summary_text

        # Duplicate doc stores cache_source_document_id pointing to d_t1_id.
        async with sessions() as session:
            dup_row = await session.get(ProposalDocument, d_dup_id)
            assert dup_row.cache_source_document_id == d_t1_id
            seals = list(await session.scalars(select(DocumentSealVerification)))
            assert len(seals) == 3

        # Re-run proposal 1 without --refresh -> ZERO new OpenAI API calls (idempotent!).
        calls_after_r1 = len(fake.responses.calls)
        r1_again = await analyze_proposal(sessions, p1_id, settings=settings, client=client, ledger=ledger, cache_store=cache)
        assert r1_again.skipped_already_analyzed == 3
        assert len(fake.responses.calls) == calls_after_r1

        # Analyze proposal 2 with SAME PDF -> Layer A hit ONLY (no contact/seal vision re-calls,
        # and proposal 1's identity association MUST NOT leak into proposal 2!).
        calls_before_p2 = len(fake.responses.calls)
        r2 = await analyze_proposal(sessions, p2_id, settings=settings, client=client, ledger=ledger, cache_store=cache)
        assert r2.cache_hits_layer_a_only == 1
        assert r2.cache_hits_layer_a_and_b == 0
        assert len(fake.responses.calls) == calls_before_p2 + 1  # identity call only
        assert r2.validity_counts["valid"] == 0  # never promoted using proposal 1's association
        async with sessions() as session:
            p2_assocs = list(
                await session.scalars(
                    select(ContactAssociation)
                    .join(ExtractedContact)
                    .where(ExtractedContact.document_id == d_p2_id)
                )
            )
            assert len(p2_assocs) == 1
            assert p2_assocs[0].validity_status == "irrelevant"
            assert p2_assocs[0].associated_person_name is None

        # --refresh forces identity + doc re-analysis cleanly.
        calls_before_refresh = len(fake.responses.calls)
        r1_refreshed = await analyze_proposal(
            sessions, p1_id, settings=settings, client=client, ledger=ledger, cache_store=cache, refresh=True
        )
        assert r1_refreshed.cache_hits_layer_a_and_b == 0
        assert len(fake.responses.calls) > calls_before_refresh
    finally:
        await engine.dispose()


async def test_analyze_proposal_budget_exceeded_resumes_only_pending_pages(tmp_path):
    pdf = _write_two_page_pdf(tmp_path / "two_pages.pdf")
    gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_handler(**kwargs):
        schema = kwargs["text_format"]
        prompt = kwargs["input"][0]["content"][0]["text"]
        if schema is ProposalIdentityProfile:
            return _resp(
                ProposalIdentityProfile(
                    proposal_number="SIA/TN/INFRA2/599498/2026",
                    company_names=["Valliammai Society"],
                ),
                input_tokens=50,
                output_tokens=20,
            )
        if schema is PageExtractionResult:
            started.set()
            await gate.wait()
            if "Page number: 1" in prompt:
                return _resp(
                    PageExtractionResult(
                        page_number=1,
                        document_sub_section="sec-1",
                        contacts=[
                            ExtractedContactLLM(
                                raw_value="9962730900",
                                normalised_value="+919962730900",
                                contact_type="mobile",
                                associated_organisation="Valliammai Society",
                                relation_to_proposal="company_general",
                                evidence_quote="Valliammai Society page 1 Dr. N. Kamaraj Director Mobile: 9962730900",
                                confidence=0.95,
                                reasoning="Page 1 mobile.",
                            )
                        ],
                    ),
                    input_tokens=50,
                    output_tokens=20,
                )
            return _resp(
                PageExtractionResult(
                    page_number=2,
                    document_sub_section="sec-2",
                    contacts=[
                        ExtractedContactLLM(
                            raw_value="9962730901",
                            normalised_value="+919962730901",
                            contact_type="mobile",
                            associated_organisation="Valliammai Society",
                            relation_to_proposal="company_general",
                            evidence_quote="Project Office Contact Mobile: 9962730901",
                            confidence=0.95,
                            reasoning="Page 2 mobile.",
                        )
                    ],
                ),
                input_tokens=50,
                output_tokens=20,
            )
        if schema is SealVerificationResult:
            return _resp(
                SealVerificationResult(
                    page_number=1,
                    has_company_seal=True,
                    has_government_seal=False,
                    has_handwritten_signature=False,
                    has_digital_signature=False,
                    seal_text="Valliammai Society",
                    seal_matches_company=True,
                    confidence=0.92,
                    visual_evidence="Round stamp.",
                ),
                input_tokens=50,
                output_tokens=20,
            )
        raise AssertionError(f"Unexpected schema {schema}")

    engine, sessions = await _make_sqlite(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(
                session, "1248679860",
                {"proposal_number": "SIA/TN/INFRA2/599498/2026", "organisation_name": "Valliammai Society"},
            )
            # Pre-seed identity profile so tight budget triggers during contact extraction.
            await proposal_repository.save_identity_profile(
                session, p.id,
                profile=ProposalIdentityProfile(
                    proposal_number="SIA/TN/INFRA2/599498/2026",
                    company_names=["Valliammai Society"],
                ).model_dump(),
                profile_hash="preseeded-hash",
            )
            d = await document_repository.get_or_create(session, p.id, "Additional", "Letter", "two_pages.pdf")
            d.document_type = "pdf"
            d.file_path = str(pdf)
            pid, did = p.id, d.id

        fake = FakeAsyncOpenAI(slow_handler)
        ledger = PostgresBudgetLedger(sessions)
        cache = PostgresDocumentCacheStore(sessions)

        tight_settings = _settings(max_llm_cost_per_proposal_usd=0.008, llm_max_output_tokens=10000)
        tight_client = OpenAIClient(settings=tight_settings, client=fake, ledger=ledger)
        task = asyncio.create_task(
            analyze_proposal(sessions, pid, settings=tight_settings, client=tight_client, ledger=ledger, cache_store=cache)
        )
        await started.wait()
        await asyncio.sleep(0.05)
        gate.set()
        run1 = await task
        assert run1.processing_status == "budget_exceeded"
        assert run1.budget_exceeded_docs == 1

        async with sessions() as session:
            doc_row = await session.get(ProposalDocument, did)
            assert doc_row.llm_extraction_status == "budget_exceeded"
            assert len(doc_row.completed_pages) == 1
            assert len(doc_row.pending_pages) == 1
            saved_after_r1 = doc_row.completed_pages[0]
            pending_after_r1 = doc_row.pending_pages[0]
            contacts_r1 = list(await session.scalars(select(ExtractedContact)))
            assert len(contacts_r1) == 1

        # Raise budget and resume -> processes ONLY the pending page + seals, keeping page 1 contact!
        calls_before_resume = len(fake.responses.calls)
        ok_settings = _settings(max_llm_cost_per_proposal_usd=1.00, llm_max_output_tokens=1000)
        ok_client = OpenAIClient(settings=ok_settings, client=fake, ledger=ledger)
        run2 = await analyze_proposal(sessions, pid, settings=ok_settings, client=ok_client, ledger=ledger, cache_store=cache)
        assert run2.processing_status == "completed"
        resumed_contact_prompts = [
            c["input"][0]["content"][0]["text"]
            for c in fake.responses.calls[calls_before_resume:]
            if c["text_format"] is PageExtractionResult
        ]
        assert len(resumed_contact_prompts) == 1
        assert f"Page number: {pending_after_r1}" in resumed_contact_prompts[0]
        assert f"Page number: {saved_after_r1}" not in resumed_contact_prompts[0]

        async with sessions() as session:
            contacts_r2 = list(await session.scalars(select(ExtractedContact)))
            assert sorted(c.page_number for c in contacts_r2) == [1, 2]
            doc_row = await session.get(ProposalDocument, did)
            assert doc_row.llm_extraction_status == "analyzed"
            assert doc_row.completed_pages == [1, 2]
            assert doc_row.pending_pages == []
    finally:
        await engine.dispose()


async def test_cli_analyze_flags_validation_dry_run_and_export(tmp_path, capsys, monkeypatch):
    parser = build_parser()
    # Mutually exclusive target required
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze"])
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "--proposal-id", "2", "--all"])

    args = parser.parse_args(
        ["analyze", "--proposal-id", "2", "--dry-run", "--refresh", "--max-budget", "1.00", "--export"]
    )
    assert args.command == "analyze"
    assert args.proposal_id == 2
    assert args.dry_run and args.refresh and args.export
    assert args.max_budget == 1.0

    # Invalid budget overrides rejected immediately.
    for bad in ("0", "-1", "nan", "inf"):
        bad_args = parser.parse_args(["analyze", "--proposal-id", "2", "--dry-run", "--max-budget", bad])
        with pytest.raises(ValueError):
            await run_analyze(bad_args, sessions=None, settings=_settings(openai_api_key=""))

    # Live analyze without OPENAI_API_KEY fails cleanly before touching DB/API.
    live_args = parser.parse_args(["analyze", "--proposal-id", "2"])
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await run_analyze(live_args, sessions=None, settings=_settings(openai_api_key=""))

    # --dry-run --export stays strictly read-only (does not write CSV).
    pdf = _write_letter_pdf(
        tmp_path / "doc.pdf",
        "Valliammai Society Authorization Letter Mobile: 9962730900 Authorized Signatory",
    )
    engine, sessions = await _make_sqlite(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(
                session, "1248679860",
                {"proposal_number": "SIA/TN/INFRA2/599498/2026", "organisation_name": "Valliammai Society"},
            )
            d = await document_repository.get_or_create(session, p.id, "Additional", "Auth", "doc.pdf")
            d.document_type = "pdf"
            d.file_path = str(pdf)
            pid = p.id

        export_dir = tmp_path / "exports"
        dry_settings = _settings(openai_api_key="", data_dir=tmp_path)
        dry_args = parser.parse_args(["analyze", "--proposal-id", str(pid), "--dry-run", "--export"])
        await run_analyze(dry_args, sessions=sessions, settings=dry_settings)
        out = capsys.readouterr().out
        assert "DRY-RUN" in out
        assert "skipped during --dry-run" in out
        assert not (export_dir / "valid_contacts.csv").exists()
        assert not (tmp_path / "export" / "valid_contacts.csv").exists()

        # Mock analyze_proposal to verify --all --export calls export and writes valid_contacts.csv.
        from app.services import offline_analysis_service

        async def fake_analyze(sess, proposal_id, **_kw):
            return offline_analysis_service.ProposalAnalysisReport(
                proposal_id=proposal_id,
                proposal_number="SIA/TN/INFRA2/599498/2026",
                single_window_number="SW/301579/2026",
                processing_status="completed",
                budget_limit_usd=1.00,
            )

        monkeypatch.setattr(offline_analysis_service, "analyze_proposal", fake_analyze)
        monkeypatch.setattr("scripts.scrape.get_settings", lambda: _settings(data_dir=tmp_path))
        all_args = parser.parse_args(["analyze", "--all", "--export"])
        await run_analyze(all_args, sessions=sessions, settings=_settings(data_dir=tmp_path))
        assert (tmp_path / "export" / "contacts.csv").is_file()
        assert (tmp_path / "export" / "valid_contacts.csv").is_file()
        with (tmp_path / "export" / "valid_contacts.csv").open(encoding="utf-8-sig") as f:
            assert len(list(csv.DictReader(f))) == 0
    finally:
        await engine.dispose()


async def test_replace_seal_verifications_clips_long_signed_date(tmp_path):
    from app.services.seal_verification_service import PageSealRecord

    engine, sessions = await _make_sqlite(tmp_path, "clip.db")
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(session, "1", {"proposal_number": "P-CLIP"})
            d = await document_repository.get_or_create(session, p.id, "Additional", "Cert", "cert.pdf")
            long_date = "Signed on 03.05.2026 and attested again on 14.06.2026 (copy)"
            rec = PageSealRecord(
                page_number=1,
                sub_section_id="sec-1",
                result=SealVerificationResult(
                    page_number=1,
                    has_company_seal=True,
                    has_government_seal=False,
                    has_handwritten_signature=True,
                    has_digital_signature=False,
                    seal_matches_company=True,
                    signed_date=long_date,
                    signatory_name="N" * 350,
                    signatory_designation="D" * 250,
                    confidence=0.95,
                    visual_evidence="Round stamp.",
                ),
                org_match_verified=True,
                matched_organisation="O" * 550,
                has_any_seal=True,
                has_any_signature=True,
                has_pdf_sig_field_hint=False,
                source_model="m" * 100,
            )
            await document_repository.replace_seal_verifications(
                session, d.id, [rec], summary_record=rec
            )
        async with sessions() as session:
            seals = await document_repository.list_seal_verifications(session, d.id)
            assert len(seals) == 1
            assert len(seals[0].signed_date) == 40
            assert len(seals[0].signatory_name) == 300
            assert len(seals[0].signatory_designation) == 200
            assert len(seals[0].matched_organisation) == 500
            assert len(seals[0].llm_model) == 80
            doc_row = await session.get(ProposalDocument, d.id)
            assert len(doc_row.seal_signed_date) == 40
    finally:
        await engine.dispose()


async def test_retrieve_pdf_content_retries_transient_http_500(monkeypatch):
    from app.services import pdf_preview_service

    sleeps: list[float] = []

    async def fake_sleep(seconds: float):
        sleeps.append(seconds)

    attempts = 0

    class FakeRetryResp:
        def __init__(self, status: int, body: bytes = b""):
            self.status = status
            self.ok = 200 <= status < 300
            self._body = body

        async def body(self):
            return self._body

    class FakeRequest:
        async def get(self, _url, timeout=180000):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return FakeRetryResp(500)
            return FakeRetryResp(200, b"%PDF-1.4 ok")

    fake_page = SimpleNamespace(context=SimpleNamespace(request=FakeRequest()))
    initial_resp = SimpleNamespace(ok=False, status=500, url="https://example.invalid/doc.pdf")
    monkeypatch.setattr(pdf_preview_service.asyncio, "sleep", fake_sleep)

    data = await pdf_preview_service.retrieve_pdf_content(fake_page, initial_resp)
    assert data == b"%PDF-1.4 ok"
    assert attempts == 2
    assert len(sleeps) == 2


async def test_priority_letters_run_first_and_stop_early_when_mobile_and_email_valid(tmp_path):
    from app.services.offline_analysis_service import is_priority_contact_letter

    assert is_priority_contact_letter("Lincoln Undertaking", "undertaking letter.pdf")
    assert is_priority_contact_letter("Covering Letter", "covering letter.pdf")
    assert is_priority_contact_letter("Additional", "cover letter.pdf")
    assert not is_priority_contact_letter("Presentation", "presentation.pdf")
    assert not is_priority_contact_letter("Declaration letter", "declaration letter.pdf")

    pdf_other = _write_letter_pdf(
        tmp_path / "other.pdf",
        "EMP report Valliammai Society Mobile: 9962730999 Email: other@valliammai.edu.in "
        "Authorized Signatory company seal",
    )
    pdf_cover = _write_letter_pdf(
        tmp_path / "covering letter.pdf",
        "Covering Letter Valliammai Society\n"
        "Dr. N. Kamaraj Director Mobile: 9962730900\n"
        "Email: director@valliammai.edu.in\n"
        "Authorized Signatory company seal",
    )

    analyzed_texts: list[str] = []

    async def handler(**kwargs):
        schema = kwargs["text_format"]
        prompt = kwargs["input"][0]["content"][0]["text"]
        if schema is ProposalIdentityProfile:
            return _resp(
                ProposalIdentityProfile(
                    proposal_number="SIA/TN/TEST/1/2026",
                    company_names=["Valliammai Society"],
                    key_people=[
                        IdentityPerson(
                            name="Dr. N. Kamaraj",
                            designation="Director",
                            role_type="applicant",
                            source_section="CAF",
                            evidence_quote="Dr. N. Kamaraj",
                        )
                    ],
                )
            )
        if schema is PageExtractionResult:
            analyzed_texts.append(prompt)
            return _resp(
                PageExtractionResult(
                    page_number=1,
                    document_sub_section="sec-1",
                    contacts=[
                        ExtractedContactLLM(
                            raw_value="9962730900",
                            normalised_value="+919962730900",
                            contact_type="mobile",
                            associated_person="Dr. N. Kamaraj",
                            associated_organisation="Valliammai Society",
                            relation_to_proposal="caf_applicant",
                            matched_identity_name="Dr. N. Kamaraj",
                            evidence_quote="Dr. N. Kamaraj Director Mobile: 9962730900",
                            confidence=0.96,
                            reasoning="Applicant mobile.",
                        ),
                        ExtractedContactLLM(
                            raw_value="director@valliammai.edu.in",
                            normalised_value="director@valliammai.edu.in",
                            contact_type="email",
                            associated_person="Dr. N. Kamaraj",
                            associated_organisation="Valliammai Society",
                            relation_to_proposal="caf_applicant",
                            matched_identity_name="Dr. N. Kamaraj",
                            evidence_quote="Email: director@valliammai.edu.in",
                            confidence=0.96,
                            reasoning="Applicant email.",
                        ),
                    ],
                    has_signature_block=True,
                    has_seal_or_stamp=True,
                )
            )
        if schema is SealVerificationResult:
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
                    confidence=0.95,
                    visual_evidence="Blue round rubber stamp.",
                )
            )
        raise AssertionError(f"Unexpected schema {schema}")

    engine, sessions = await _make_sqlite(tmp_path, "priority.db")
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(
                session, "1", {"proposal_number": "SIA/TN/TEST/1/2026", "organisation_name": "Valliammai Society"}
            )
            # Insert non-priority doc BEFORE Covering Letter to verify priority-first ordering.
            d_other = await document_repository.get_or_create(session, p.id, "Additional", "EMP Report", "other.pdf")
            d_other.document_type = "pdf"
            d_other.file_path = str(pdf_other)
            d_cover = await document_repository.get_or_create(session, p.id, "Additional", "Covering Letter", "covering letter.pdf")
            d_cover.document_type = "pdf"
            d_cover.file_path = str(pdf_cover)
            pid, d_other_id = p.id, d_other.id

        settings = _settings(stop_when_mobile_and_email_found=True)
        fake = FakeAsyncOpenAI(handler)
        ledger = PostgresBudgetLedger(sessions)
        cache = PostgresDocumentCacheStore(sessions)
        client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

        report = await analyze_proposal(sessions, pid, settings=settings, client=client, ledger=ledger, cache_store=cache)
        assert report.processing_status == "completed"
        assert report.stopped_early_contacts_found is True
        assert report.analyzed_docs == 1
        assert report.validity_counts["valid"] == 2
        assert len(analyzed_texts) == 1
        assert "Covering Letter" in analyzed_texts[0]
        assert "EMP report" not in analyzed_texts[0]

        async with sessions() as session:
            other_row = await session.get(ProposalDocument, d_other_id)
            assert other_row.llm_extraction_status is None
    finally:
        await engine.dispose()


async def test_openai_client_honors_retry_after_header_on_429():
    import random
    import httpx
    from openai import RateLimitError
    from pydantic import BaseModel

    class Dummy(BaseModel):
        ok: bool

    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    calls = 0

    async def handler(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            req = httpx.Request("POST", "https://api.openai.com/v1/responses")
            resp = httpx.Response(429, headers={"retry-after": "12"}, request=req)
            raise RateLimitError("rate limited", response=resp, body=None)
        return _resp(Dummy(ok=True))

    settings = _settings(llm_max_retries=2)
    client = OpenAIClient(
        settings=settings,
        client=FakeAsyncOpenAI(handler),
        sleep=fake_sleep,
        rng=random.Random(0),
        base_backoff_seconds=1.0,
        max_backoff_seconds=60.0,
    )
    result = await client.extract_structured_text(
        stage="identity", system_prompt="sys", user_text="txt", schema=Dummy, proposal_id=1
    )
    assert result.parsed.ok is True
    assert sleeps == [12.0]
