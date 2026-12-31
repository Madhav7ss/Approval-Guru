"""Tests for POST /api/scraping/run?count=... and optional count on /api/scraping/start."""
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.schemas.scraping import StartScrapingRequest
from app.services.job_manager import manager


def test_run_endpoint_accepts_optional_count_and_defaults_to_all(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    get_settings.cache_clear()
    captured: list[StartScrapingRequest] = []

    async def fake_start(request: StartScrapingRequest):
        captured.append(request)
        return 10

    monkeypatch.setattr(manager, "start", fake_start)
    client = TestClient(app)
    headers = {"X-API-Key": "test-key"}
    try:
        # No count -> ALL proposals with clean default filters (no "string" placeholders)
        r1 = client.post("/api/scraping/run", headers=headers)
        assert r1.status_code == 202
        assert r1.json()["requested_count"] == "all"
        assert captured[-1].max_proposals is None
        assert captured[-1].filters.activity is None

        # Explicit count=2 -> 2 proposals
        r2 = client.post("/api/scraping/run?count=2&refresh=true", headers=headers)
        assert r2.status_code == 202
        assert r2.json()["requested_count"] == 2
        assert r2.json()["refresh"] is True
        assert captured[-1].max_proposals == 2
        assert captured[-1].refresh is True

        # Explicit count=0 -> ALL proposals
        r3 = client.post("/api/scraping/run?count=0", headers=headers)
        assert r3.status_code == 202
        assert r3.json()["requested_count"] == "all"
        assert captured[-1].max_proposals == 0

        # Negative count rejected
        r4 = client.post("/api/scraping/run?count=-1", headers=headers)
        assert r4.status_code == 422

        # /start with empty body also defaults to ALL
        r5 = client.post("/api/scraping/start", headers=headers)
        assert r5.status_code == 202
        assert r5.json()["requested_count"] == "all"
        assert captured[-1].max_proposals is None
    finally:
        get_settings.cache_clear()
