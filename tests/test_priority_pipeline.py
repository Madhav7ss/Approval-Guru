"""Tests for Step 1 priority letters + Step 2 pipelined background download/LLM check."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.database.base import Base
from app.models import (ContactAssociation, ExtractedContact, Proposal, ProposalDocument)
from app.services import (caf_extraction_service, offline_analysis_service,
                          part_b_extraction_service, pdf_preview_service, pipeline_service)
from app.services.offline_analysis_service import ProposalAnalysisReport
from app.services.part_b_extraction_service import DocumentEntry


def _entry(idx: int, name: str, file_name: str) -> DocumentEntry:
    return DocumentEntry(
        index=idx,
        section="Additional",
        document_name=name,
        file_name=file_name,
        description=name,
    )


async def _make_db(tmp_path: Path, name: str):
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / name).as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


async def _insert_valid_contact(sessions, proposal_id: int, doc_id: int, ctype: str, val: str):
    async with sessions() as session, session.begin():
        session.add(
            ExtractedContact(
                proposal_id=proposal_id,
                document_id=doc_id,
                contact_value=val,
                normalised_value=val,
                contact_type=ctype,
                page_number=1,
                char_start=0,
                char_end=len(val),
                surrounding_text=val,
                extraction_method="llm_text",
                evidence_verified=True,
                association=ContactAssociation(
                    association_category="Applicant Contact",
                    confidence_level="High",
                    confidence_score=0.95,
                    evidence_description="sealed_and_verified",
                    evidence_text=val,
                    verification_status="valid",
                    validity_status="valid",
                    is_document_sealed=True,
                ),
            )
        )


def _patch_common(monkeypatch, tmp_path: Path, entries: list[DocumentEntry], downloaded: list[str]):
    class FakePage:
        url = "https://parivesh.nic.in/newupgrade/#/report/ec?proposalId=12345"

        async def wait_for_timeout(self, _ms):
            return None

    async def fake_settle(_page, _ms=1000):
        return None

    async def fake_extract_caf(_page):
        return caf_extraction_service.CafData(
            proposal={"proposal_number": "SIA/TN/INFRA2/1/2026"},
            organisation={"organisation_name": "Acme Ltd", "email": "info@acme.in", "mobile_number": "xxxxxx1111"},
            applicant={"applicant_name": "Test User", "designation": "Director", "email": "u@acme.in", "mobile_number": "xxxxxx1111"},
        )

    async def fake_discover(_page):
        return entries

    async def fake_preview(_page, entry: DocumentEntry, folder: Path):
        downloaded.append(entry.document_name)
        await asyncio.sleep(0.01)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{entry.index}.pdf"
        path.write_bytes(b"%PDF-1.4")
        return path, f"https://example.invalid/{entry.index}.pdf"

    monkeypatch.setattr(pipeline_service, "settle", fake_settle)
    monkeypatch.setattr(caf_extraction_service, "extract_caf", fake_extract_caf)
    monkeypatch.setattr(part_b_extraction_service, "discover_documents", fake_discover)
    monkeypatch.setattr(pdf_preview_service, "process_document_preview", fake_preview)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXTRACTION_MODE", "llm")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")
    monkeypatch.setenv("STOP_WHEN_MOBILE_AND_EMAIL_FOUND", "true")
    monkeypatch.setenv("REQUEST_DELAY_SECONDS", "0")
    get_settings.cache_clear()
    return FakePage()


async def test_step1_priority_hit_skips_all_other_downloads_and_llm(tmp_path: Path, monkeypatch):
    engine, sessions = await _make_db(tmp_path, "s1.db")
    downloaded: list[str] = []
    analyzed_calls: list[dict] = []
    entries = [
        _entry(1, "EMP Report", "emp.pdf"),
        _entry(2, "Declaration letter", "declaration.pdf"),
        _entry(3, "Covering Letter", "covering letter.pdf"),
        _entry(4, "Lincoln Undertaking", "undertaking letter.pdf"),
    ]
    page = _patch_common(monkeypatch, tmp_path, entries, downloaded)

    async def fake_analyze(sess, pid, **_kw):
        analyzed_calls.append(_kw)
        async with sess() as session:
            docs = list(await session.scalars(select(ProposalDocument).where(ProposalDocument.proposal_id == pid)))
        await _insert_valid_contact(sess, pid, docs[0].id, "mobile", "+919962730900")
        await _insert_valid_contact(sess, pid, docs[0].id, "email", "u@acme.in")
        return ProposalAnalysisReport(
            proposal_id=pid, proposal_number="P1", single_window_number=None,
            processing_status="completed", budget_limit_usd=1.0, analyzed_docs=len(docs),
        )

    monkeypatch.setattr(offline_analysis_service, "analyze_proposal", fake_analyze)
    try:
        pid = await pipeline_service.process_proposal(SimpleNamespace(), page, sessions)
        assert pid == 1
        assert downloaded == ["Covering Letter", "Lincoln Undertaking"]
        assert len(analyzed_calls) == 1
        assert analyzed_calls[0].get("only_priority_letters") is True
        async with sessions() as session:
            prop = await session.get(Proposal, pid)
            assert prop.processing_status == "completed"
    finally:
        get_settings.cache_clear()
        await engine.dispose()


async def test_step2_pipelines_downloads_and_stops_when_missing_email_found(tmp_path: Path, monkeypatch):
    engine, sessions = await _make_db(tmp_path, "s2.db")
    downloaded: list[str] = []
    analyzed_doc_names: list[str] = []
    entries = [
        _entry(1, "EMP Report", "emp.pdf"),                 # Tier 2
        _entry(2, "Greenbelt Plan", "greenbelt.pdf"),       # Tier 2
        _entry(3, "EC Compliance", "compliance.pdf"),       # Tier 3
        _entry(4, "Declaration letter", "declaration.pdf"), # Tier 1 (checked first in Step 2!)
        _entry(5, "Covering Letter", "covering.pdf"),       # Priority Step 1 (mobile only)
    ]
    page = _patch_common(monkeypatch, tmp_path, entries, downloaded)

    async def fake_analyze(sess, pid, **kw):
        if kw.get("only_priority_letters"):
            async with sess() as session:
                docs = list(await session.scalars(select(ProposalDocument).where(ProposalDocument.proposal_id == pid)))
            # Step 1 finds ONLY valid mobile -> must proceed to Step 2 to find valid email!
            await _insert_valid_contact(sess, pid, docs[0].id, "mobile", "+919962730900")
            return ProposalAnalysisReport(
                proposal_id=pid, proposal_number="P1", single_window_number=None,
                processing_status="completed", budget_limit_usd=1.0, analyzed_docs=1,
            )
        target_ids = kw["target_document_ids"]
        assert len(target_ids) == 1
        tid = next(iter(target_ids))
        async with sess() as session:
            doc = await session.get(ProposalDocument, tid)
            analyzed_doc_names.append(doc.document_name)
        if doc.document_name == "Declaration letter":
            await _insert_valid_contact(sess, pid, tid, "email", "director@acme.in")
        return ProposalAnalysisReport(
            proposal_id=pid, proposal_number="P1", single_window_number=None,
            processing_status="completed", budget_limit_usd=1.0, analyzed_docs=1,
        )

    monkeypatch.setattr(offline_analysis_service, "analyze_proposal", fake_analyze)
    try:
        pid = await pipeline_service.process_proposal(SimpleNamespace(), page, sessions)
        assert pid == 1
        # Step 1 checked Covering Letter; Step 2 checked Declaration letter (Tier 1) FIRST
        # and immediately stopped LLM calls once email was found!
        assert downloaded[0] == "Covering Letter"
        assert downloaded[1] == "Declaration letter"
        assert analyzed_doc_names == ["Declaration letter"]
        assert "EC Compliance" not in analyzed_doc_names
        assert "EMP Report" not in analyzed_doc_names
        async with sessions() as session:
            prop = await session.get(Proposal, pid)
            assert prop.processing_status == "completed"
    finally:
        get_settings.cache_clear()
        await engine.dispose()
