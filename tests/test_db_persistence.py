import asyncio
from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.core.exceptions import LLMBudgetExceededError
from app.database.base import Base
from app.models import (ContactAssociation, ExtractedContact, LLMUsageLog, Proposal,
                        ProposalDocument)
from app.repositories import contact_repository, document_repository, proposal_repository
from app.repositories.budget_repository import PostgresBudgetLedger
from app.repositories.cache_repository import PostgresDocumentCacheStore
from app.schemas.llm_extraction import SealVerificationResult
from app.services.contact_validation_service import ValidatedContact
from app.services.openai_client import TokenUsage
from app.services.page_triage_service import (AssociationCacheEntry, AssociationCacheKey,
                                              CachedAssociation, CachedContactRaw,
                                              DocumentCacheEntry, DocumentCacheKey,
                                              resolve_document_cache, triage_pdf)
from app.services.seal_verification_service import (DocumentSealVerificationOutput, PageSealRecord,
                                                    SubSectionSealLookup)
from app.services.validity_gate_service import GatedContact, ValidityDecision


async def _make_sqlite_sessions(tmp_path: Path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'phase9_test.db').as_posix()}"
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def _settings(**overrides) -> Settings:
    base = {
        "extraction_mode": "llm",
        "max_llm_cost_per_proposal_usd": 1.00,
        "openai_model_text": "gpt-6-luna",
        "openai_model_vision": "gpt-6-luna",
        "openai_model_review": "gpt-6-luna",
        "extraction_version": "v1",
        "prompt_version": "v1",
        "schema_version": "v1",
    }
    base.update(overrides)
    return Settings(**base)


def _validated_contact(**overrides) -> ValidatedContact:
    base = {
        "document_id": 1,
        "page_number": 1,
        "extraction_method": "llm_vision",
        "document_sub_section": "sec-1",
        "source_model": "gpt-6-luna",
        "raw_value": "9862730900",
        "normalised_value": "+919862730900",
        "contact_type": "mobile",
        "associated_person": "Dr. N. Kamaraj",
        "designation": "Director (P&D)",
        "associated_organisation": "Valliammai Society",
        "relation_to_proposal": "caf_applicant",
        "original_relation_to_proposal": "caf_applicant",
        "matched_identity_name": "Dr. N. Kamaraj, Ph.D",
        "name_match_score": 0.92,
        "org_match_score": 1.0,
        "co_applicant_confirmed": False,
        "evidence_quote": "N KAMRAJ Mobile No. 9862730900",
        "evidence_verified": False,
        "confidence": 0.85,
        "is_visually_ambiguous": True,
        "reasoning": "Read from Speed Post receipt.",
        "initial_reading_value": "9862730900",
        "high_dpi_reading_value": "9962730900",
        "readings_agree": False,
        "needs_review": True,
        "review_reasons": ("initial_and_300dpi_readings_disagree",),
        "validation_notes": (),
    }
    base.update(overrides)
    return ValidatedContact(**base)


def _seal_record(page_number: int = 2, has_company_seal: bool = True) -> PageSealRecord:
    return PageSealRecord(
        page_number=page_number,
        sub_section_id="sec-1",
        result=SealVerificationResult(
            page_number=page_number,
            document_sub_section="sec-1",
            has_company_seal=has_company_seal,
            has_government_seal=False,
            has_handwritten_signature=True,
            has_digital_signature=False,
            seal_text="Valliammai Society",
            seal_matches_company=True,
            signatory_name="Dr. N. Kamaraj",
            signatory_designation="Director (P&D)",
            signed_date="11.11.2026",
            confidence=0.95,
            visual_evidence="Blue circular rubber stamp at bottom-right.",
        ),
        org_match_verified=True,
        matched_organisation="Valliammai Society",
        has_any_seal=has_company_seal,
        has_any_signature=True,
        has_pdf_sig_field_hint=False,
        source_model="gpt-6-luna",
    )


async def test_repository_crud_identity_checkpoints_seals_and_gated_contacts(tmp_path):
    engine, sessions = await _make_sqlite_sessions(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(
                session, "1248679860", {"proposal_number": "SIA/TN/INFRA2/599498/2026"}
            )
            await proposal_repository.save_identity_profile(
                session,
                p.id,
                profile={"company_names": ["Valliammai Society"], "co_applicant_entities": ["M/s. SRM IST"]},
                profile_hash="a" * 64,
                allowlisted_text='{"company_names": ["Valliammai Society"]}',
            )
            await proposal_repository.set_processing_status(session, p.id, "budget_exceeded")
            doc = await document_repository.get_or_create(
                session, p.id, "Other", "1", "12 noc.pdf"
            )
            await document_repository.update_triage_and_cache_meta(
                session,
                doc.id,
                file_sha256="b" * 64,
                document_tier=1,
                has_pdf_sig_field=True,
                extraction_version="v1",
                prompt_version="v1",
                schema_version="v1",
                cached_identity_profile_hash="a" * 64,
            )
            await document_repository.update_page_checkpoints(
                session,
                doc.id,
                llm_extraction_status="budget_exceeded",
                completed_pages=[1],
                pending_pages=[2, 3],
                seal_completed_pages=[2],
                seal_pending_pages=[3],
            )
            seal = _seal_record(page_number=2, has_company_seal=True)
            await document_repository.replace_seal_verifications(
                session, doc.id, [seal], summary_record=seal
            )

            conflict = _validated_contact(document_id=doc.id)
            valid = _validated_contact(
                document_id=doc.id,
                page_number=2,
                raw_value="office@valliammai.edu.in",
                normalised_value="office@valliammai.edu.in",
                contact_type="email",
                extraction_method="llm_text",
                initial_reading_value=None,
                high_dpi_reading_value=None,
                readings_agree=None,
                evidence_verified=True,
                confidence=0.96,
                is_visually_ambiguous=False,
                needs_review=False,
                review_reasons=(),
                relation_to_proposal="company_general",
            )
            gated = [
                GatedContact(
                    contact=conflict,
                    seal_lookup=SubSectionSealLookup("sec-1", "signed_only", None, False),
                    decision=ValidityDecision(
                        validity_status="needs_review",
                        is_document_sealed=False,
                        seal_page_number=None,
                        has_company_seal=False,
                        has_government_seal=False,
                        has_signature=True,
                        has_pdf_sig_field_hint=False,
                        sub_section_id="sec-1",
                        reasons=("conflicting_mobile_readings", "signed_without_circular_or_govt_seal"),
                    ),
                ),
                GatedContact(
                    contact=valid,
                    seal_lookup=SubSectionSealLookup("sec-1", "sealed", seal, False),
                    decision=ValidityDecision(
                        validity_status="valid",
                        is_document_sealed=True,
                        seal_page_number=2,
                        has_company_seal=True,
                        has_government_seal=False,
                        has_signature=True,
                        has_pdf_sig_field_hint=False,
                        sub_section_id="sec-1",
                        reasons=("sealed_and_verified",),
                    ),
                ),
            ]
            await contact_repository.replace_gated_for_document(session, p.id, doc.id, gated)
            proposal_id, doc_id = p.id, doc.id

        async with sessions() as session:
            prof, prof_hash = await proposal_repository.get_identity_profile(session, proposal_id)
            assert prof["company_names"] == ["Valliammai Society"]
            assert prof_hash == "a" * 64
            prop = await session.get(Proposal, proposal_id)
            assert prop.processing_status == "budget_exceeded"

            stored_doc = await session.get(ProposalDocument, doc_id)
            assert stored_doc.file_sha256 == "b" * 64
            assert stored_doc.completed_pages == [1]
            assert stored_doc.pending_pages == [2, 3]
            assert stored_doc.seal_completed_pages == [2]
            assert stored_doc.seal_pending_pages == [3]
            assert stored_doc.has_company_seal is True
            assert stored_doc.seal_page_number == 2

            seals = await document_repository.list_seal_verifications(session, doc_id)
            assert len(seals) == 1
            assert seals[0].org_match_verified is True

            valid_only = await contact_repository.search(
                session, proposal_id=proposal_id, validity_status="valid", sealed_only=True
            )
            assert [c.normalised_value for c in valid_only] == ["office@valliammai.edu.in"]

            review_only = await contact_repository.search(
                session, proposal_id=proposal_id, validity_status="needs_review"
            )
            assert len(review_only) == 1
            assert review_only[0].initial_reading_value == "9862730900"
            assert review_only[0].high_dpi_reading_value == "9962730900"
            assert review_only[0].readings_agree is False
            assert "conflicting_mobile_readings" in review_only[0].association.decision_reasons
    finally:
        await engine.dispose()


async def test_budget_ledger_lifecycle_idempotency_and_concurrency(tmp_path):
    engine, sessions = await _make_sqlite_sessions(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(session, "1", {"proposal_number": "P/1"})
            pid = p.id

        ledger = PostgresBudgetLedger(sessions)
        r1 = await ledger.reserve(
            proposal_id=pid, document_id=None, stage="identity",
            model="gpt-6-luna", reserved_cost_usd=0.05, max_budget_usd=0.10,
        )
        r2 = await ledger.reserve(
            proposal_id=pid, document_id=None, stage="contact_text",
            model="gpt-6-luna", reserved_cost_usd=0.05, max_budget_usd=0.10,
        )
        with pytest.raises(LLMBudgetExceededError):
            await ledger.reserve(
                proposal_id=pid, document_id=None, stage="contact_text",
                model="gpt-6-luna", reserved_cost_usd=0.01, max_budget_usd=0.10,
            )

        # Idempotent commit & release (calling twice does not corrupt state).
        usage = TokenUsage(input_tokens=1000, output_tokens=200, estimated_cost_usd=0.0002,
                           cached_input_tokens=100)
        await ledger.commit(r1, usage)
        await ledger.commit(r1, usage)
        await ledger.release(r1, reason="ignored_after_commit")
        await ledger.release(r2, reason="rate_limit")
        await ledger.release(r2, reason="duplicate_release")
        assert await ledger.proposal_spend_usd(pid) == pytest.approx(0.0002)

        # Uncertain reservation remains counted conservatively.
        r3 = await ledger.reserve(
            proposal_id=pid, document_id=None, stage="contact_vision",
            model="gpt-6-luna", reserved_cost_usd=0.04, max_budget_usd=0.10,
        )
        await ledger.mark_uncertain(r3, reason="APITimeoutError")
        await ledger.release(r3, reason="must_not_free_uncertain")
        assert await ledger.proposal_spend_usd(pid) == pytest.approx(0.0402)

        # Concurrent reservations cannot exceed budget.
        p2_id = None
        async with sessions() as session, session.begin():
            p2 = await proposal_repository.upsert(session, "2", {"proposal_number": "P/2"})
            p2_id = p2.id
        results = await asyncio.gather(
            *[
                ledger.reserve(
                    proposal_id=p2_id, document_id=None, stage="contact_vision",
                    model="gpt-6-luna", reserved_cost_usd=0.04, max_budget_usd=0.09,
                )
                for _ in range(5)
            ],
            return_exceptions=True,
        )
        ok = [r for r in results if not isinstance(r, Exception)]
        blocked = [r for r in results if isinstance(r, LLMBudgetExceededError)]
        assert len(ok) == 2
        assert len(blocked) == 3

        # CHECK constraint rejects invalid status values.
        with pytest.raises(IntegrityError):
            async with sessions() as session, session.begin():
                session.add(
                    LLMUsageLog(
                        reservation_id="bad-status",
                        proposal_id=pid,
                        processing_stage="identity",
                        model="gpt-6-luna",
                        status="invalid_status",
                        reserved_cost_usd=0.01,
                    )
                )
    finally:
        await engine.dispose()


async def test_postgres_document_cache_store_layers_and_duplicate_inserts(tmp_path):
    pdf = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Proposal document text for cache persistence test." * 2)
    doc.save(pdf)
    doc.close()

    engine, sessions = await _make_sqlite_sessions(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p1 = await proposal_repository.upsert(session, "10", {"proposal_number": "P/10"})
            p2 = await proposal_repository.upsert(session, "20", {"proposal_number": "P/20"})
            d1 = await document_repository.get_or_create(session, p1.id, "E", "PFR", "pfr.pdf")
            d2 = await document_repository.get_or_create(session, p2.id, "E", "PFR", "pfr.pdf")
            p1_id, p2_id, d1_id, d2_id = p1.id, p2.id, d1.id, d2.id

        store = PostgresDocumentCacheStore(sessions)
        settings = _settings()
        triage = triage_pdf(pdf, document_name="PFR")
        doc_key = DocumentCacheKey.from_settings(triage.file_sha256, settings)
        entry = DocumentCacheEntry(
            key=doc_key,
            source_proposal_id=p1_id,
            source_document_id=d1_id,
            triage=triage,
            page_texts={1: "Proposal document text"},
            raw_contacts=[
                CachedContactRaw(
                    raw_value="9812345670",
                    normalised_value="+919812345670",
                    contact_type="mobile",
                    page_number=1,
                    extraction_method="llm_text",
                )
            ],
            seal_results=[{"page_number": 1, "has_company_seal": True}],
        )
        # Duplicate concurrent-style inserts are safe no-ops.
        await store.put_document_entry(entry)
        await store.put_document_entry(entry)

        assoc = AssociationCacheEntry(
            key=AssociationCacheKey(document_key=doc_key, identity_profile_hash="hash-p1"),
            source_proposal_id=p1_id,
            source_document_id=d1_id,
            associations=[
                CachedAssociation(
                    normalised_value="+919812345670",
                    page_number=1,
                    associated_person_name="Director One",
                    validity_status="valid",
                )
            ],
        )
        await store.put_association_entry(assoc)
        await store.put_association_entry(assoc)

        # Same hash -> Layer A + B hit with rebound target FKs.
        hit_same = await resolve_document_cache(
            store, file_sha256=triage.file_sha256, target_proposal_id=p2_id,
            target_document_id=d2_id, settings=settings, identity_profile_hash="hash-p1",
        )
        assert hit_same is not None
        assert hit_same.layer_a_hit and hit_same.layer_b_hit
        assert hit_same.cache_source_document_id == d1_id
        assert hit_same.contacts[0].document_id == d2_id
        assert hit_same.associations[0].proposal_id == p2_id

        # Different profile hash -> Layer A hit ONLY; zero association leakage!
        hit_diff = await resolve_document_cache(
            store, file_sha256=triage.file_sha256, target_proposal_id=p2_id,
            target_document_id=d2_id, settings=settings, identity_profile_hash="hash-p2",
        )
        assert hit_diff is not None
        assert hit_diff.layer_a_hit and not hit_diff.layer_b_hit
        assert hit_diff.needs_association_rerun is True
        assert hit_diff.associations == []
    finally:
        await engine.dispose()


async def test_transaction_rollback_preserves_existing_rows(tmp_path):
    engine, sessions = await _make_sqlite_sessions(tmp_path)
    try:
        async with sessions() as session, session.begin():
            p = await proposal_repository.upsert(session, "99", {"proposal_number": "P/99"})
            d = await document_repository.get_or_create(session, p.id, "Other", "Doc", "doc.pdf")
            session.add(
                ExtractedContact(
                    proposal_id=p.id, document_id=d.id, contact_value="9812345670",
                    normalised_value="+919812345670", contact_type="mobile", page_number=1,
                    char_start=0, char_end=10, surrounding_text="ctx", extraction_method="ocr",
                    association=ContactAssociation(
                        association_category="Unknown Association",
                        confidence_level="Low",
                        confidence_score=0.2,
                        evidence_description="legacy",
                        evidence_text="legacy",
                    ),
                )
            )
            pid, did = p.id, d.id

        # Failing transaction rolls back cleanly.
        with pytest.raises(RuntimeError):
            async with sessions() as session, session.begin():
                bad = _validated_contact(document_id=did)
                gated = [
                    GatedContact(
                        contact=bad,
                        seal_lookup=SubSectionSealLookup("sec-1", "no_seal", None, False),
                        decision=ValidityDecision(
                            "unverified_no_seal", False, None, False, False, False, False, "sec-1"
                        ),
                    )
                ]
                await contact_repository.replace_gated_for_document(session, pid, did, gated)
                raise RuntimeError("simulated mid-transaction failure")

        async with sessions() as session:
            rows = list(await session.scalars(select(ExtractedContact)))
            assert len(rows) == 1
            assert rows[0].extraction_method == "ocr"
            assert rows[0].association.validity_status == "needs_review"
    finally:
        await engine.dispose()
