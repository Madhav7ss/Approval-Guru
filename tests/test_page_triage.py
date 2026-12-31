from pathlib import Path

import pymupdf
import pytest

from app.core.config import Settings
from app.schemas.llm_extraction import IdentityPerson, ProposalIdentityProfile
from app.services.page_triage_service import (AssociationCacheEntry, AssociationCacheKey,
                                              CachedAssociation, CachedContactRaw,
                                              DocumentCacheEntry, DocumentCacheKey,
                                              InMemoryDocumentCacheStore, classify_document_tier,
                                              compute_file_sha256, render_page_png,
                                              resolve_document_cache, triage_pdf)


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
        "max_vision_pages_per_doc": 15,
    }
    base.update(overrides)
    return Settings(**base)


def _make_blank_image_bytes() -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), 0)
    pix.clear_with(240)
    return pix.tobytes("png")


def _build_digital_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def _build_scanned_pdf(path: Path, page_count: int) -> Path:
    img = _make_blank_image_bytes()
    doc = pymupdf.open()
    for _ in range(page_count):
        page = doc.new_page()
        page.insert_image(page.rect, stream=img)
    doc.save(path)
    doc.close()
    return path


def test_sha256_calculation_and_duplicate_detection(tmp_path):
    p1 = _build_digital_pdf(tmp_path / "a.pdf", ["Hello proposal document text."])
    p2 = tmp_path / "b.pdf"
    p2.write_bytes(p1.read_bytes())
    p3 = _build_digital_pdf(tmp_path / "c.pdf", ["Different proposal document text."])

    assert compute_file_sha256(p1) == compute_file_sha256(p2)
    assert compute_file_sha256(p1) != compute_file_sha256(p3)
    assert len(compute_file_sha256(p1)) == 64


def test_digital_scanned_and_drawing_only_page_classification(tmp_path):
    pdf = tmp_path / "mixed.pdf"
    doc = pymupdf.open()

    # Page 1: digital text
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Letter of Authorization\nFor Acme Pvt Ltd\nContact Person: Mr. Ravi Kumar, "
        "Director. Mobile: 9812345670 Email: ravi@acme.in",
    )
    # Page 2: scanned image only
    p2 = doc.new_page()
    p2.insert_image(p2.rect, stream=_make_blank_image_bytes())
    # Page 3: vector drawing only (no text, no image)
    p3 = doc.new_page()
    shape = p3.new_shape()
    shape.draw_rect(pymupdf.Rect(50, 50, 400, 400))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    doc.save(pdf)
    doc.close()

    result = triage_pdf(pdf, document_name="Mixed Doc", file_name="mixed.pdf")
    assert [p.kind for p in result.pages] == [
        "digital_text",
        "scanned_or_layered",
        "drawing_only",
    ]
    assert result.text_contact_candidates == [1]
    assert result.vision_contact_candidates == [2]


def test_mrc_layered_ccitt_scan_detected():
    real_mrc = Path(r"data\documents\1248679860\29\doc-000.pdf")
    if not real_mrc.exists():
        pytest.skip("Valliammai doc-000.pdf not present locally")

    result = triage_pdf(
        real_mrc,
        document_name="1",
        file_name="12 noc for ground water clearance.pdf",
    )
    assert result.page_count >= 1
    assert result.pages[0].kind == "scanned_or_layered"
    assert result.pages[0].has_mrc_layer is True
    assert any("CCITTFaxDecode" in f for f in result.pages[0].image_filters)
    png = render_page_png(real_mrc, 1, dpi=96)
    assert png.startswith(b"\x89PNG")


def test_document_tier_classification():
    assert classify_document_tier("Letter of Authorization", "auth.pdf") == 1
    assert classify_document_tier("Undertaking", "undertaking.pdf") == 1
    assert classify_document_tier("Declaration letter", "dec.pdf") == 1
    assert classify_document_tier("Covering Letter", "cover.pdf") == 1
    assert classify_document_tier("EDS Reply", "eds.pdf") == 1
    assert classify_document_tier("Form-1a", "form 1a.pdf") == 1
    assert classify_document_tier("Consent to Operate", "cto.pdf") == 1
    assert classify_document_tier("Consent to Establish", "cte.pdf") == 1
    assert classify_document_tier("Fire NOC", "noc.pdf") == 1
    assert classify_document_tier("EC Certificate", "ec.pdf") == 1
    assert classify_document_tier("PFR", "pfr.pdf") == 1

    assert classify_document_tier("EMP Report", "emp.pdf") == 2
    assert classify_document_tier("Conceptual Plan", "cp.pdf") == 2
    assert classify_document_tier("ETP Adequacy Report", "adequacy.pdf") == 2
    assert classify_document_tier("Greenbelt Plan", "gb.pdf") == 2
    assert classify_document_tier("Presentation", "seac.pdf") == 2
    assert classify_document_tier("Budgetary provision", "budget.pdf") == 2

    assert classify_document_tier("EC compliance", "ec compliance.pdf") == 3
    assert classify_document_tier("Lease Document", "lease deed.pdf") == 3
    assert classify_document_tier("Plant Layout", "layout.pdf") == 3
    assert classify_document_tier("Schematic diagram", "schematic.pdf") == 3


def test_vision_page_limit_and_first_last_priority(tmp_path):
    pdf = _build_scanned_pdf(tmp_path / "big_scan.pdf", page_count=20)
    result = triage_pdf(pdf, document_name="Big Scan", max_vision_pages=6)

    assert len(result.vision_contact_candidates) == 6
    assert 1 in result.vision_contact_candidates
    assert 2 in result.vision_contact_candidates
    assert 19 in result.vision_contact_candidates
    assert 20 in result.vision_contact_candidates
    assert len(result.deferred_vision_pages) == 14

    details = {p.page_number: p.recommended_detail for p in result.pages}
    assert details[1] == "high"
    assert details[20] == "high"
    middle_selected = [p for p in result.vision_contact_candidates if p not in (1, 2, 19, 20)]
    assert all(details[p] == "low" for p in middle_selected)


def test_candidate_selection_and_sub_letter_boundaries(tmp_path):
    pdf = _build_digital_pdf(
        tmp_path / "bundle.pdf",
        [
            "Ref: ABC/01\nDate: 01/01/2026\nTo\nThe Chairman\nSub: Authorization\n"
            "Please contact Mr. Alpha regarding the project. Thanking you\n"
            "Yours faithfully\nFor Alpha Pvt Ltd\nAuthorized Signatory",
            "Ref: ABC/02\nDate: 02/01/2026\nTo\nThe Engineer\nSub: NOC Renewal\n"
            "Mobile: 9812345670\nEmail: office@alpha.in\n"
            "Yours faithfully\nAuthorized Signatory",
        ],
    )
    profile = ProposalIdentityProfile(
        company_names=["Alpha Pvt Ltd"],
        key_people=[
            IdentityPerson(
                name="Mr. Alpha",
                designation="Director",
                role_type="director",
                source_section="CAF",
                evidence_quote="Mr. Alpha",
            )
        ],
    )
    result = triage_pdf(pdf, document_name="Bundle", identity_profile=profile)

    assert len(result.sub_sections) == 2
    assert result.sub_sections[0].start_page == 1 and result.sub_sections[0].end_page == 1
    assert result.sub_sections[1].start_page == 2 and result.sub_sections[1].end_page == 2
    assert result.text_contact_candidates == [1, 2]
    assert result.seal_candidate_pages == [1, 2]


async def test_layer_a_and_layer_b_cache_reuse_and_fk_isolation(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "shared.pdf", ["Shared PDF text for proposal."])
    sha = compute_file_sha256(pdf)
    settings = _settings()
    triage = triage_pdf(pdf, document_name="PFR", file_sha256=sha)
    store = InMemoryDocumentCacheStore()
    doc_key = DocumentCacheKey.from_settings(sha, settings)

    await store.put_document_entry(
        DocumentCacheEntry(
            key=doc_key,
            source_proposal_id=100,
            source_document_id=10,
            triage=triage,
            page_texts={1: "Shared PDF text"},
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
    )
    await store.put_association_entry(
        AssociationCacheEntry(
            key=AssociationCacheKey(document_key=doc_key, identity_profile_hash="hash-proposal-100"),
            source_proposal_id=100,
            source_document_id=10,
            associations=[
                CachedAssociation(
                    normalised_value="+919812345670",
                    page_number=1,
                    associated_person_name="Director A",
                    validity_status="valid",
                )
            ],
        )
    )

    # Same SHA-256, different proposal, SAME identity_profile_hash -> Layer A + Layer B hit.
    same_profile = await resolve_document_cache(
        store,
        file_sha256=sha,
        target_proposal_id=200,
        target_document_id=20,
        settings=settings,
        identity_profile_hash="hash-proposal-100",
    )
    assert same_profile is not None
    assert same_profile.layer_a_hit is True
    assert same_profile.layer_b_hit is True
    assert same_profile.needs_association_rerun is False
    assert same_profile.cache_source_document_id == 10
    assert same_profile.contacts[0].proposal_id == 200
    assert same_profile.contacts[0].document_id == 20
    assert same_profile.associations[0].proposal_id == 200
    assert same_profile.associations[0].document_id == 20
    assert same_profile.associations[0].association.associated_person_name == "Director A"

    # Same SHA-256, different proposal, DIFFERENT identity_profile_hash -> Layer A hit ONLY.
    diff_profile = await resolve_document_cache(
        store,
        file_sha256=sha,
        target_proposal_id=300,
        target_document_id=30,
        settings=settings,
        identity_profile_hash="hash-proposal-300",
    )
    assert diff_profile is not None
    assert diff_profile.layer_a_hit is True
    assert diff_profile.layer_b_hit is False
    assert diff_profile.needs_association_rerun is True
    assert diff_profile.cache_source_document_id == 10
    assert diff_profile.contacts[0].proposal_id == 300
    assert diff_profile.contacts[0].document_id == 30
    # Must NEVER expose proposal 100's identity associations!
    assert diff_profile.associations == []


async def test_cache_invalidated_when_versions_or_models_change(tmp_path):
    pdf = _build_digital_pdf(tmp_path / "doc.pdf", ["Sample text content for cache key test."])
    sha = compute_file_sha256(pdf)
    base_settings = _settings()
    triage = triage_pdf(pdf, document_name="PFR", file_sha256=sha)
    store = InMemoryDocumentCacheStore()
    await store.put_document_entry(
        DocumentCacheEntry(
            key=DocumentCacheKey.from_settings(sha, base_settings),
            source_proposal_id=1,
            source_document_id=1,
            triage=triage,
        )
    )

    for changed in (
        {"extraction_version": "v2"},
        {"prompt_version": "v2"},
        {"schema_version": "v2"},
        {"openai_model_text": "other-text-model"},
        {"openai_model_vision": "other-vision-model"},
    ):
        miss = await resolve_document_cache(
            store,
            file_sha256=sha,
            target_proposal_id=2,
            target_document_id=2,
            settings=_settings(**changed),
        )
        assert miss is None, f"Expected cache miss for {changed}"


async def test_no_duplicate_analysis_when_sha256_matches(tmp_path):
    p1 = _build_digital_pdf(tmp_path / "enclosure_pfr.pdf", ["Duplicate PFR document content."])
    p2 = tmp_path / "additional_pfr.pdf"
    p2.write_bytes(p1.read_bytes())

    store = InMemoryDocumentCacheStore()
    settings = _settings()
    analysis_calls = 0

    async def process_once(path: Path, proposal_id: int, doc_id: int, profile_hash: str):
        nonlocal analysis_calls
        sha = compute_file_sha256(path)
        hit = await resolve_document_cache(
            store,
            file_sha256=sha,
            target_proposal_id=proposal_id,
            target_document_id=doc_id,
            settings=settings,
            identity_profile_hash=profile_hash,
        )
        if hit is not None:
            return hit
        analysis_calls += 1
        triage = triage_pdf(path, document_name="PFR", file_sha256=sha)
        doc_key = DocumentCacheKey.from_settings(sha, settings)
        await store.put_document_entry(
            DocumentCacheEntry(
                key=doc_key, source_proposal_id=proposal_id, source_document_id=doc_id, triage=triage
            )
        )
        await store.put_association_entry(
            AssociationCacheEntry(
                key=AssociationCacheKey(document_key=doc_key, identity_profile_hash=profile_hash),
                source_proposal_id=proposal_id,
                source_document_id=doc_id,
                associations=[],
            )
        )
        return None

    first = await process_once(p1, 1, 31, "prof-1")
    second = await process_once(p2, 1, 33, "prof-1")
    assert first is None
    assert second is not None
    assert second.cache_source_document_id == 31
    assert second.target_document_id == 33
    assert analysis_calls == 1
