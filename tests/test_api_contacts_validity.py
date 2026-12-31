import csv
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.database.base import Base
from app.database.connection import get_session
from app.main import app
from app.models import (Applicant, ContactAssociation, ExtractedContact, Organisation, Proposal,
                        ProposalDocument)
from scripts.scrape import VALID_CONTACTS_HEADERS, export, write_valid_contacts_csv


async def _seed_sqlite(tmp_path: Path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'api_phase10.db').as_posix()}"
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async with sessions() as session, session.begin():
        p = Proposal(
            portal_proposal_id="1248679860",
            proposal_number="SIA/TN/INFRA2/599498/2026",
            single_window_number="SW/301579/2026",
            organisation_name="Valliammai Society",
            processing_status="completed",
            raw_caf_text="INTERNAL_ALLOWLIST_ONLY",
        )
        session.add(p)
        await session.flush()
        # CAF default mobile/landline must NEVER appear in valid exports or API contact records.
        session.add(
            Applicant(
                proposal_id=p.id,
                applicant_name="Dr. N. Kamaraj",
                mobile_number="xxxxxx0001",
                email="director@valliammai.edu.in",
            )
        )
        session.add(
            Organisation(
                proposal_id=p.id,
                organisation_name="Valliammai Society",
                mobile_number="xxxxxx0002",
                landline_number="044-24747236",
            )
        )
        doc = ProposalDocument(
            proposal_id=p.id,
            section="Additional Information",
            document_name="Letter of Authorization",
            file_name="auth.pdf",
            extraction_status="extracted",
        )
        session.add(doc)
        await session.flush()

        # 1. Valid & sealed contact
        session.add(
            ExtractedContact(
                proposal_id=p.id,
                document_id=doc.id,
                contact_value="+91 99627 30900",
                normalised_value="+919962730900",
                contact_type="mobile",
                page_number=1,
                char_start=0,
                char_end=15,
                surrounding_text="=CMD|'/C calc'!A0",
                extraction_method="llm_vision",
                evidence_verified=True,
                document_sub_section="sec-1",
                initial_reading_value="9962730900",
                high_dpi_reading_value="9962730900",
                readings_agree=True,
                association=ContactAssociation(
                    associated_person_name="Dr. N. Kamaraj",
                    associated_designation="Director",
                    associated_organisation="Valliammai Society",
                    association_category="Applicant Contact",
                    confidence_level="High",
                    confidence_score=0.95,
                    evidence_description="Sealed authorization letter",
                    evidence_text="@SUM(1+1)",
                    verification_status="valid",
                    validity_status="valid",
                    relation_to_proposal="caf_applicant",
                    matched_identity_name="Dr. N. Kamaraj",
                    is_document_sealed=True,
                    seal_page_number=2,
                    document_sub_section="sec-1",
                    co_applicant_confirmed=False,
                    decision_reasons=["sealed_and_verified"],
                    decision_notes=["pdf_sig_field_present_hint_only"],
                    llm_model="gpt-6-luna",
                    llm_reasoning="PRIVATE_INTERNAL_REASONING",
                ),
            )
        )
        # 2. Needs review (unsealed signed letter)
        session.add(
            ExtractedContact(
                proposal_id=p.id,
                document_id=doc.id,
                contact_value="office@valliammai.edu.in",
                normalised_value="office@valliammai.edu.in",
                contact_type="email",
                page_number=1,
                char_start=0,
                char_end=24,
                surrounding_text="-dangerous",
                extraction_method="llm_text",
                evidence_verified=True,
                document_sub_section="sec-2",
                association=ContactAssociation(
                    associated_person_name="Dr. N. Kamaraj",
                    associated_organisation="Valliammai Society",
                    association_category="Company Contact",
                    confidence_level="High",
                    confidence_score=0.90,
                    evidence_description="Signed without circular seal",
                    evidence_text="Email: office@valliammai.edu.in",
                    verification_status="needs_review",
                    validity_status="needs_review",
                    relation_to_proposal="company_general",
                    is_document_sealed=False,
                    document_sub_section="sec-2",
                    decision_reasons=["signed_without_circular_or_govt_seal"],
                    llm_reasoning="PRIVATE_INTERNAL_REASONING_2",
                ),
            )
        )
        # 3. Irrelevant consultant contact
        session.add(
            ExtractedContact(
                proposal_id=p.id,
                document_id=doc.id,
                contact_value="9811122233",
                normalised_value="+919811122233",
                contact_type="mobile",
                page_number=2,
                char_start=0,
                char_end=10,
                surrounding_text="Consultant",
                extraction_method="llm_text",
                evidence_verified=True,
                association=ContactAssociation(
                    associated_person_name="Consultant X",
                    association_category="Environmental Consultant Contact",
                    confidence_level="High",
                    confidence_score=0.90,
                    evidence_description="Consultant contact",
                    evidence_text="Consultant X: 9811122233",
                    verification_status="irrelevant",
                    validity_status="irrelevant",
                    relation_to_proposal="consultant",
                    is_document_sealed=False,
                    decision_reasons=["relation:consultant"],
                ),
            )
        )
        proposal_id = p.id
    return engine, sessions, proposal_id


async def test_api_contacts_schema_filters_auth_and_privacy(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    get_settings.cache_clear()
    engine, sessions, proposal_id = await _seed_sqlite(tmp_path)

    async def override_get_session():
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = override_get_session
    try:
        client = TestClient(app)
        headers = {"X-API-Key": "test-secret"}

        # Auth still required.
        assert client.get("/api/contacts").status_code == 401
        assert client.get("/api/contacts?validity_status=valid").status_code == 401

        # Filter by validity_status=valid.
        res = client.get("/api/contacts?validity_status=valid", headers=headers)
        assert res.status_code == 200
        data = res.json()
        assert len(data) == 1
        item = data[0]
        assert item["normalised_value"] == "+919962730900"
        assert item["evidence_verified"] is True
        assoc = item["association"]
        for field in (
            "validity_status", "relation_to_proposal", "matched_identity_name",
            "is_document_sealed", "seal_page_number", "document_sub_section",
            "co_applicant_confirmed", "decision_reasons", "decision_notes",
        ):
            assert field in assoc
        assert assoc["validity_status"] == "valid"
        assert assoc["is_document_sealed"] is True
        assert assoc["seal_page_number"] == 2
        # Never leak internal LLM reasoning or raw CAF text.
        assert "llm_reasoning" not in assoc
        assert "PRIVATE_INTERNAL_REASONING" not in res.text
        assert "INTERNAL_ALLOWLIST_ONLY" not in res.text
        assert "xxxxxx0001" not in res.text
        assert "xxxxxx0002" not in res.text

        # sealed_only filter
        res_sealed = client.get("/api/contacts?sealed_only=true", headers=headers)
        assert [c["normalised_value"] for c in res_sealed.json()] == ["+919962730900"]

        # Proposal-level contacts endpoint supports new filters too.
        res_prop = client.get(
            f"/api/proposals/{proposal_id}/contacts?validity_status=needs_review",
            headers=headers,
        )
        assert [c["normalised_value"] for c in res_prop.json()] == ["office@valliammai.edu.in"]
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        await engine.dispose()


async def test_csv_exports_valid_only_formula_protection_and_empty_case(tmp_path):
    engine, sessions, _ = await _seed_sqlite(tmp_path)
    export_dir = tmp_path / "export"
    try:
        all_count, valid_count = await export(sessions=sessions, export_dir=export_dir)
        assert all_count == 3
        assert valid_count == 1

        # Legacy contacts.csv preserved.
        with (export_dir / "contacts.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3
        assert "proposal_number" in reader.fieldnames
        assert "single_window_number" in reader.fieldnames

        # valid_contacts.csv contains ONLY validity_status='valid'.
        with (export_dir / "valid_contacts.csv").open(encoding="utf-8-sig", newline="") as f:
            v_reader = csv.DictReader(f)
            v_rows = list(v_reader)
        assert v_reader.fieldnames == VALID_CONTACTS_HEADERS
        assert len(v_rows) == 1
        row = v_rows[0]
        assert row["validity_status"] == "valid"
        assert row["is_document_sealed"] == "True"
        assert row["seal_page_number"] == "2"
        assert row["document_sub_section"] == "sec-1"
        assert row["evidence_verified"] == "True"
        # Formula injection neutralised with leading apostrophe.
        assert row["contact_value"].startswith("'+91")
        assert row["evidence_text"].startswith("'@SUM")
        # No internal reasoning or CAF default phone values leaked.
        raw_csv = (export_dir / "valid_contacts.csv").read_text(encoding="utf-8-sig")
        assert "PRIVATE_INTERNAL_REASONING" not in raw_csv
        assert "xxxxxx0001" not in raw_csv
        assert "xxxxxx0002" not in raw_csv
        assert "044-24747236" not in raw_csv

        # Empty export writes header only.
        empty_path = export_dir / "empty_valid.csv"
        count = await write_valid_contacts_csv(
            empty_path, sessions=sessions, validity_status="valid", sealed_only=False
        )
        assert count == 1
        empty_sealed = export_dir / "empty_unsealed_review.csv"
        zero = await write_valid_contacts_csv(
            empty_sealed, sessions=sessions, validity_status="unverified_no_seal", sealed_only=True
        )
        assert zero == 0
        with empty_sealed.open(encoding="utf-8-sig", newline="") as f:
            e_reader = csv.DictReader(f)
            assert e_reader.fieldnames == VALID_CONTACTS_HEADERS
            assert list(e_reader) == []
    finally:
        await engine.dispose()
