"""Unit tests for priority-letter-first mobile extraction on the main (rules) pipeline."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.database.base import Base
from app.services import (caf_extraction_service, part_b_extraction_service, pdf_preview_service,
                          pipeline_service)
from app.services.part_b_extraction_service import DocumentEntry
from app.services.pdf_extraction_service import PageText, PdfText


def _entry(idx: int, name: str, file_name: str) -> DocumentEntry:
    return DocumentEntry(
        index=idx,
        section="Additional",
        document_name=name,
        file_name=file_name,
        description=name,
    )


def test_is_priority_letter_matches_expected_documents():
    assert pipeline_service.is_priority_letter(_entry(10, "Lincoln Undertaking", "undertaking letter.pdf"))
    assert pipeline_service.is_priority_letter(_entry(11, "Declaration letter", "declaration letter.pdf"))
    assert pipeline_service.is_priority_letter(_entry(12, "Covering Letter", "covering letter.pdf"))
    assert pipeline_service.is_priority_letter(_entry(13, "Additional", "cover letter.pdf"))
    assert not pipeline_service.is_priority_letter(_entry(9, "Presentation", "seac presentation.pdf"))
    assert not pipeline_service.is_priority_letter(_entry(14, "Undertaking", "notes.docx"))


@pytest.mark.parametrize(
    "priority_text,expect_other_called",
    [
        ("Authorized Signatory Mobile: 9840910624", False),
        ("Email only: info@acme.in", True),
    ],
)
async def test_process_proposal_checks_priority_letters_first(
    tmp_path: Path, monkeypatch, priority_text: str, expect_other_called: bool
):
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'prio.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    processed_names: list[str] = []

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

    entries = [
        _entry(1, "Presentation", "presentation.pdf"),
        _entry(10, "Lincoln Undertaking", "undertaking letter.pdf"),
        _entry(11, "Declaration letter", "declaration letter.pdf"),
        _entry(12, "Covering Letter", "covering letter.pdf"),
    ]

    async def fake_discover(_page):
        return entries

    async def fake_preview(_page, entry, folder: Path):
        processed_names.append(entry.document_name)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{entry.index}.pdf"
        path.write_bytes(b"%PDF-1.4")
        return path, f"https://example.invalid/{entry.index}.pdf"

    def fake_extract_pdf(path: Path):
        idx = int(path.stem)
        text = priority_text if idx == 10 else "No contacts on this page."
        return PdfText(pages=[PageText(1, text, "text")], page_count=1)

    monkeypatch.setattr(pipeline_service, "settle", fake_settle)
    monkeypatch.setattr(caf_extraction_service, "extract_caf", fake_extract_caf)
    monkeypatch.setattr(part_b_extraction_service, "discover_documents", fake_discover)
    monkeypatch.setattr(pdf_preview_service, "process_document_preview", fake_preview)
    monkeypatch.setattr(pipeline_service, "extract_pdf", fake_extract_pdf)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_DELAY_SECONDS", "0")
    get_settings.cache_clear()

    try:
        pid = await pipeline_service.process_proposal(SimpleNamespace(), FakePage(), sessions)
        assert pid == 1
        assert processed_names[:3] == [
            "Lincoln Undertaking",
            "Declaration letter",
            "Covering Letter",
        ]
        if expect_other_called:
            assert "Presentation" in processed_names
        else:
            assert "Presentation" not in processed_names
    finally:
        get_settings.cache_clear()
        await engine.dispose()
