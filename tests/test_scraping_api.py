"""Tests for scraping start API count handling, full-list-first orchestration, and manual CAPTCHA."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.database.base import Base
from app.main import app
from app.models import ScrapingJob
from app.schemas.scraping import StartScrapingRequest
from app.services import caf_extraction_service, pipeline_service, proposal_service, search_service
from app.services.job_manager import manager


def test_start_scraping_request_defaults_to_all():
    req = StartScrapingRequest()
    assert req.max_proposals is None
    assert StartScrapingRequest(max_proposals=0).max_proposals == 0
    assert StartScrapingRequest(max_proposals=3).max_proposals == 3


def test_scraping_start_api_accepts_optional_count(monkeypatch):
    monkeypatch.setenv("API_KEY", "scrape-test-key")
    get_settings.cache_clear()
    captured: list[StartScrapingRequest] = []

    async def fake_start(request: StartScrapingRequest):
        captured.append(request)
        return 42

    monkeypatch.setattr(manager, "start", fake_start)
    client = TestClient(app)
    headers = {"X-API-Key": "scrape-test-key"}
    try:
        # Empty body -> ALL proposals
        r1 = client.post("/api/scraping/start", headers=headers)
        assert r1.status_code == 202
        assert r1.json()["requested_count"] == "all"
        assert captured[-1].max_proposals is None

        # Empty JSON object -> ALL proposals
        r2 = client.post("/api/scraping/start", json={}, headers=headers)
        assert r2.status_code == 202
        assert r2.json()["requested_count"] == "all"
        assert captured[-1].max_proposals is None

        # Explicit 0 -> ALL proposals
        r3 = client.post("/api/scraping/start", json={"max_proposals": 0}, headers=headers)
        assert r3.status_code == 202
        assert r3.json()["requested_count"] == "all"

        # Explicit count -> processes exactly that count
        r4 = client.post("/api/scraping/start", json={"max_proposals": 3}, headers=headers)
        assert r4.status_code == 202
        assert r4.json()["requested_count"] == 3
        assert captured[-1].max_proposals == 3

        # Negative count rejected
        r5 = client.post("/api/scraping/start", json={"max_proposals": -1}, headers=headers)
        assert r5.status_code == 422
    finally:
        get_settings.cache_clear()


def test_identity_from_uses_five_non_phone_fields():
    caf = caf_extraction_service.CafData(
        proposal={"proposal_number": "P1"},
        organisation={"organisation_name": "Acme Ltd", "email": "info@acme.in", "mobile_number": "xxxxxx9999"},
        applicant={
            "applicant_name": "Ada Lovelace",
            "designation": "Director",
            "email": "ada@acme.in",
            "mobile_number": "xxxxxx8888",
        },
    )
    identity = pipeline_service.identity_from(caf)
    assert identity.applicant_name == "Ada Lovelace"
    assert identity.company_name == "Acme Ltd"
    assert not hasattr(identity, "applicant_mobile_masked")
    assert not hasattr(identity, "company_mobile_masked")


@pytest.mark.parametrize("max_proposals,expected_opened", [(None, ["P1", "P2", "P3"]), (0, ["P1", "P2", "P3"]), (2, ["P1", "P2"])])
async def test_run_search_job_collects_full_list_first_and_respects_count(
    tmp_path: Path, monkeypatch, max_proposals, expected_opened
):
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'scrape.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    events: list[str] = []

    class FakeContext:
        pages = []

        async def new_page(self):
            return FakePage(url="about:blank")

    class FakePage:
        def __init__(self, url="https://parivesh.nic.in/newupgrade/#/trackYourProposal/V1"):
            self.url = url
            self.context = FakeContext()

        async def wait_for_timeout(self, _ms):
            return None

        async def close(self):
            return None

    class FakeBrowser:
        def __init__(self, headless=False):
            self.headless = headless
            self.page = FakePage()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def goto(self, page, url):
            page.url = url

        async def screenshot(self, *args, **kwargs):
            return None

    async def fake_open(_browser):
        return FakePage()

    async def fake_apply(_page, _filters):
        return None

    async def fail_if_auto_captcha(_page):
        raise AssertionError("Automated handle_captcha must NOT be called; CAPTCHA stays manual")

    async def fake_wait(_page, _resume=None):
        events.append("wait_for_results_manual")
        return True

    async def fake_total(_page):
        return 3

    async def fake_collect(_page):
        events.append("collect_full_list")
        return [
            {"proposal_number": "P1", "_page_index": 0, "_href": "#/report/ec?proposalId=1"},
            {"proposal_number": "P2", "_page_index": 0, "_href": "#/report/ec?proposalId=2"},
            {"proposal_number": "P3", "_page_index": 1, "_href": "#/report/ec?proposalId=3"},
        ]

    async def fake_process(_browser, _detail, _sessions, listed=None):
        events.append(f"process:{listed['proposal_number']}")
        return 1

    monkeypatch.setattr(pipeline_service, "PortalBrowser", FakeBrowser)
    monkeypatch.setattr(search_service, "open_advanced_search", fake_open)
    monkeypatch.setattr(search_service, "apply_filters", fake_apply)
    monkeypatch.setattr(search_service, "handle_captcha", fail_if_auto_captcha)
    monkeypatch.setattr(search_service, "wait_for_results", fake_wait)
    monkeypatch.setattr(proposal_service, "total_results", fake_total)
    monkeypatch.setattr(proposal_service, "collect_result_list", fake_collect)
    monkeypatch.setattr(pipeline_service, "process_proposal", fake_process)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_DELAY_SECONDS", "0")
    get_settings.cache_clear()

    try:
        req = StartScrapingRequest(max_proposals=max_proposals)
        job_id = await pipeline_service.create_job(req, sessions=sessions)
        await pipeline_service.run_search_job(job_id, req, sessions=sessions)

        assert events == ["wait_for_results_manual", "collect_full_list"] + [
            f"process:{p}" for p in expected_opened
        ]
        assert (tmp_path / "export" / "contacts.csv").is_file()
        assert (tmp_path / "export" / "valid_contacts.csv").is_file()
        async with sessions() as session:
            job = await session.get(ScrapingJob, job_id)
            assert job.job_status == "completed"
            assert job.total_proposals == len(expected_opened)
            assert job.processed_proposals == len(expected_opened)
            assert job.failed_proposals == 0
    finally:
        get_settings.cache_clear()
        await engine.dispose()


async def test_job_manager_uses_proactor_thread_when_loop_lacks_subprocess(monkeypatch):
    import asyncio
    from app.services import job_manager as jm_mod

    seen_loop_type: list[str] = []

    async def fake_create_job(_req):
        return 77

    async def fake_run(job_id, _req, resume, sessions=None):
        seen_loop_type.append(type(asyncio.get_running_loop()).__name__)
        assert job_id == 77
        assert sessions is not None
        assert resume is not None
        await asyncio.wait_for(resume.wait(), timeout=2.0)

    monkeypatch.setattr(pipeline_service, "create_job", fake_create_job)
    monkeypatch.setattr(pipeline_service, "run_search_job", fake_run)
    monkeypatch.setattr(jm_mod, "_needs_proactor_thread", lambda: True)

    local_mgr = jm_mod.JobManager()
    jid = await local_mgr.start(StartScrapingRequest(auto_continue=False))
    assert jid == 77
    assert local_mgr.is_running(77)
    local_mgr.signal_resume()
    local_mgr._thread.join(timeout=5)
    assert not local_mgr.is_running(77)
    assert seen_loop_type == ["ProactorEventLoop"]
