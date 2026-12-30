from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app


def test_contact_endpoints_require_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "api_key", "secret")
    client = TestClient(app)
    for url in ("/api/contacts", "/api/proposals", "/api/scraping/1/status"):
        assert client.get(url).status_code == 401
    assert client.get("/health").status_code == 200


def test_api_closed_when_no_key_is_configured(monkeypatch):
    monkeypatch.setattr(get_settings(), "api_key", "")
    assert TestClient(app).get("/api/contacts").status_code == 503
