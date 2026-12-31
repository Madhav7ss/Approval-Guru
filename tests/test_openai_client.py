import asyncio
import base64
import logging
import random
from types import SimpleNamespace

import httpx
import pytest
from openai import (APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError,
                    InternalServerError, RateLimitError)
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError
from app.services.openai_client import (ImageInput, InMemoryBudgetLedger, OpenAIClient,
                                        compute_cost_usd, estimate_upper_bound_cost_usd)


class SampleSchema(BaseModel):
    label: str
    score: float


def make_settings(**overrides) -> Settings:
    base = {
        "openai_api_key": "sk-test-key",
        "openai_model_text": "gpt-6-luna",
        "openai_model_vision": "gpt-6-luna",
        "openai_model_review": "gpt-6-luna",
        "extraction_mode": "llm",
        "max_llm_cost_per_proposal_usd": 1.00,
        "openai_input_cost_per_1m_usd": 0.10,
        "openai_output_cost_per_1m_usd": 0.50,
        "llm_concurrency": 3,
        "llm_max_output_tokens": 1000,
        "llm_max_retries": 2,
    }
    base.update(overrides)
    return Settings(**base)


def make_response(parsed: BaseModel | None, *, input_tokens: int = 1000, output_tokens: int = 200,
                  cached_tokens: int | None = None):
    details = SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens is not None else None
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=details,
        total_tokens=input_tokens + output_tokens,
    )
    return SimpleNamespace(output_parsed=parsed, usage=usage)


def http_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return httpx.Response(status_code, request=request)


class FakeResponses:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.active = 0
        self.max_active = 0

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            outcome = self.outcomes.pop(0)
            if callable(outcome):
                return await outcome(**kwargs)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        finally:
            self.active -= 1


class FakeAsyncOpenAI:
    def __init__(self, outcomes):
        self.responses = FakeResponses(outcomes)


async def test_model_selection_from_configuration():
    settings = make_settings(
        openai_model_text="model-text-env",
        openai_model_vision="model-vision-env",
        openai_model_review="model-review-env",
    )
    fake = FakeAsyncOpenAI([
        make_response(SampleSchema(label="a", score=0.9)),
        make_response(SampleSchema(label="b", score=0.8)),
        make_response(SampleSchema(label="c", score=0.7)),
    ])
    client = OpenAIClient(settings=settings, client=fake)

    r_text = await client.extract_structured_text(
        stage="identity", system_prompt="sys", user_text="hello", schema=SampleSchema, proposal_id=1)
    r_vis = await client.extract_structured_vision(
        stage="seal_vision", system_prompt="sys", user_text="inspect",
        images=[ImageInput(data=b"pngbytes", detail="high")], schema=SampleSchema, proposal_id=1)
    r_rev = await client.review_structured(
        stage="review", system_prompt="sys", user_text="review", schema=SampleSchema, proposal_id=1)

    assert [r_text.model, r_vis.model, r_rev.model] == [
        "model-text-env", "model-vision-env", "model-review-env"]
    assert [c["model"] for c in fake.responses.calls] == [
        "model-text-env", "model-vision-env", "model-review-env"]


async def test_responses_api_text_and_image_payload_formats():
    settings = make_settings()
    raw_png = b"\x89PNG\r\n\x1a\nfake"
    fake = FakeAsyncOpenAI([
        make_response(SampleSchema(label="ok", score=1.0), input_tokens=2500, output_tokens=150,
                      cached_tokens=500),
    ])
    client = OpenAIClient(settings=settings, client=fake)

    result = await client.extract_structured_vision(
        stage="contact_vision",
        system_prompt="Extract contacts",
        user_text="Page 1",
        images=[ImageInput(data=raw_png, media_type="image/png", detail="high")],
        schema=SampleSchema,
        proposal_id=42,
        document_id=7,
    )

    assert result.parsed == SampleSchema(label="ok", score=1.0)
    assert result.attempts == 1
    call = fake.responses.calls[0]
    assert call["instructions"] == "Extract contacts"
    assert call["text_format"] is SampleSchema
    assert call["max_output_tokens"] == 1000
    parts = call["input"][0]["content"]
    assert parts[0] == {"type": "input_text", "text": "Page 1"}
    expected_b64 = base64.b64encode(raw_png).decode("ascii")
    assert parts[1] == {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{expected_b64}",
        "detail": "high",
    }


def test_token_and_cost_calculations_include_image_tokens():
    # 1,000,000 input tokens ($0.10) + 1,000,000 output tokens ($0.50) = $0.60
    assert compute_cost_usd(
        input_tokens=1_000_000, output_tokens=1_000_000,
        input_rate_per_1m=0.10, output_rate_per_1m=0.50,
    ) == pytest.approx(0.60)

    text_bound = estimate_upper_bound_cost_usd(
        system_prompt="sys", user_text="hello", images=(),
        max_output_tokens=2000, input_rate_per_1m=0.10, output_rate_per_1m=0.50,
    )
    vision_bound = estimate_upper_bound_cost_usd(
        system_prompt="sys", user_text="hello",
        images=[ImageInput(data=b"img", detail="high")],
        max_output_tokens=2000, input_rate_per_1m=0.10, output_rate_per_1m=0.50,
    )
    # Output reservation alone = 2000 * 0.50 / 1_000_000 = $0.001
    assert text_bound > 0.001
    # High-detail image adds 2048 * 0.10 / 1_000_000 = $0.0002048
    assert vision_bound - text_bound == pytest.approx(2048 * 0.10 / 1_000_000)

    schema_bound = estimate_upper_bound_cost_usd(
        system_prompt="sys", user_text="hello", images=(),
        max_output_tokens=2000, input_rate_per_1m=0.10, output_rate_per_1m=0.50,
        schema=SampleSchema,
    )
    assert schema_bound > text_bound


async def test_conservative_reservation_and_reconciliation():
    settings = make_settings(max_llm_cost_per_proposal_usd=0.05)
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        # Actual usage includes image input tokens (4000) + output tokens (500)
        make_response(SampleSchema(label="reconciled", score=0.95),
                      input_tokens=4000, output_tokens=500, cached_tokens=100),
    ])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

    result = await client.extract_structured_vision(
        stage="contact_vision", system_prompt="sys", user_text="page",
        images=[ImageInput(data=b"abc", detail="high")],
        schema=SampleSchema, proposal_id=1, document_id=2, max_output_tokens=2000,
    )

    expected_actual = (4000 * 0.10 / 1_000_000) + (500 * 0.50 / 1_000_000)
    assert result.usage.estimated_cost_usd == pytest.approx(expected_actual)
    assert result.usage.cached_input_tokens == 100
    assert await ledger.proposal_spend_usd(1) == pytest.approx(expected_actual)
    [entry] = ledger.entries_for_proposal(1)
    assert entry.status == "committed"
    assert entry.reserved_cost_usd > expected_actual


async def test_concurrent_requests_cannot_exceed_budget():
    # Each request reserves at least: (256 + 6 + 0)*0.10/1e6 + 10000*0.50/1e6 = $0.0050262
    # Budget allows exactly 1 concurrent request; the other 2 MUST be blocked before sending.
    settings = make_settings(
        max_llm_cost_per_proposal_usd=0.008,
        llm_concurrency=3,
        llm_max_output_tokens=10000,
    )
    ledger = InMemoryBudgetLedger()
    gate = asyncio.Event()

    async def slow_parse(**_kwargs):
        await gate.wait()
        return make_response(SampleSchema(label="slow", score=1.0), input_tokens=100, output_tokens=50)

    fake = FakeAsyncOpenAI([slow_parse, slow_parse, slow_parse])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger)

    async def run_one():
        return await client.extract_structured_text(
            stage="contact_text", system_prompt="sys", user_text="abc",
            schema=SampleSchema, proposal_id=9,
        )

    tasks = [asyncio.create_task(run_one()) for _ in range(3)]
    await asyncio.sleep(0.05)
    gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    succeeded = [r for r in results if not isinstance(r, Exception)]
    rejected = [r for r in results if isinstance(r, LLMBudgetExceededError)]
    assert len(succeeded) == 1
    assert len(rejected) == 2
    assert len(fake.responses.calls) == 1


async def test_retries_on_429_and_5xx_with_backoff_and_release():
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    settings = make_settings(llm_max_retries=2)
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        RateLimitError("rate limited", response=http_response(429), body=None),
        InternalServerError("server error", response=http_response(500), body=None),
        make_response(SampleSchema(label="ok", score=0.8), input_tokens=500, output_tokens=100),
    ])
    client = OpenAIClient(
        settings=settings, client=fake, ledger=ledger,
        sleep=fake_sleep, rng=random.Random(0), base_backoff_seconds=1.0,
    )

    result = await client.extract_structured_text(
        stage="contact_text", system_prompt="sys", user_text="text",
        schema=SampleSchema, proposal_id=5,
    )

    assert result.attempts == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]
    entries = ledger.entries_for_proposal(5)
    assert [e.status for e in entries] == ["released", "released", "committed"]


async def test_timeout_marks_reservation_uncertain_and_retries():
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    settings = make_settings(llm_max_retries=1)
    ledger = InMemoryBudgetLedger()
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    fake = FakeAsyncOpenAI([
        APITimeoutError(request=request),
        make_response(SampleSchema(label="ok", score=0.9), input_tokens=200, output_tokens=50),
    ])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger, sleep=fake_sleep)

    result = await client.extract_structured_text(
        stage="contact_text", system_prompt="sys", user_text="text",
        schema=SampleSchema, proposal_id=6,
    )

    assert result.attempts == 2
    entries = ledger.entries_for_proposal(6)
    assert [e.status for e in entries] == ["uncertain", "committed"]
    # Uncertain reservation stays counted conservatively against the proposal budget.
    spend = await ledger.proposal_spend_usd(6)
    assert spend == pytest.approx(entries[0].reserved_cost_usd + result.usage.estimated_cost_usd)


async def test_authentication_error_fails_fast_and_releases_reservation():
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    settings = make_settings(llm_max_retries=3)
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        AuthenticationError("bad key", response=http_response(401), body=None),
    ])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger, sleep=fake_sleep)

    with pytest.raises(LLMProcessingError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="text",
            schema=SampleSchema, proposal_id=7,
        )

    assert len(fake.responses.calls) == 1
    assert sleeps == []
    assert await ledger.proposal_spend_usd(7) == 0.0
    assert [e.status for e in ledger.entries_for_proposal(7)] == ["released"]


async def test_connection_error_retries_and_releases():
    async def no_sleep(_delay: float):
        pass

    settings = make_settings(llm_max_retries=1)
    ledger = InMemoryBudgetLedger()
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    fake = FakeAsyncOpenAI([
        APIConnectionError(request=request),
        APIConnectionError(request=request),
    ])
    client = OpenAIClient(settings=settings, client=fake, ledger=ledger, sleep=no_sleep)

    with pytest.raises(LLMProcessingError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="text",
            schema=SampleSchema, proposal_id=8,
        )

    assert len(fake.responses.calls) == 2
    assert await ledger.proposal_spend_usd(8) == 0.0
    assert [e.status for e in ledger.entries_for_proposal(8)] == ["released", "released"]


@pytest.mark.parametrize("bad_budget", [None, "", "   ", 0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_pilot_budget_values_rejected(bad_budget):
    with pytest.raises(ValidationError):
        make_settings(extraction_mode="llm", max_llm_cost_per_proposal_usd=bad_budget)


async def test_no_raw_pii_in_logs(caplog):
    caplog.set_level(logging.INFO, logger="app.services.openai_client")
    secret_phone = "9876543211"
    secret_email = "director.secret@example.org"
    fake = FakeAsyncOpenAI([
        make_response(SampleSchema(label=secret_phone, score=1.0), input_tokens=100, output_tokens=50),
    ])
    client = OpenAIClient(settings=make_settings(), client=fake)

    await client.extract_structured_text(
        stage="contact_text",
        system_prompt=f"Look for {secret_email}",
        user_text=f"Call {secret_phone} or email {secret_email}",
        schema=SampleSchema,
        proposal_id=10,
        document_id=3,
    )

    combined = "\n".join(record.getMessage() for record in caplog.records)
    assert "LLM call completed" in combined
    assert secret_phone not in combined
    assert secret_email not in combined


async def test_missing_usage_marks_reservation_uncertain():
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        SimpleNamespace(output_parsed=SampleSchema(label="ok", score=1.0), usage=None),
    ])
    client = OpenAIClient(settings=make_settings(), client=fake, ledger=ledger)

    with pytest.raises(LLMProcessingError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="text",
            schema=SampleSchema, proposal_id=11,
        )

    [entry] = ledger.entries_for_proposal(11)
    assert entry.status == "uncertain"
    assert await ledger.proposal_spend_usd(11) == pytest.approx(entry.reserved_cost_usd)


async def test_missing_parsed_output_still_commits_usage():
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        make_response(None, input_tokens=300, output_tokens=100),
    ])
    client = OpenAIClient(settings=make_settings(), client=fake, ledger=ledger)

    with pytest.raises(LLMProcessingError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="text",
            schema=SampleSchema, proposal_id=12,
        )

    [entry] = ledger.entries_for_proposal(12)
    assert entry.status == "committed"
    expected = (300 * 0.10 / 1_000_000) + (100 * 0.50 / 1_000_000)
    assert await ledger.proposal_spend_usd(12) == pytest.approx(expected)


async def test_bad_request_fails_fast_and_releases_reservation():
    ledger = InMemoryBudgetLedger()
    fake = FakeAsyncOpenAI([
        BadRequestError("invalid payload", response=http_response(400), body=None),
    ])
    client = OpenAIClient(settings=make_settings(llm_max_retries=3), client=fake, ledger=ledger)

    with pytest.raises(LLMProcessingError):
        await client.extract_structured_text(
            stage="identity", system_prompt="sys", user_text="text",
            schema=SampleSchema, proposal_id=13,
        )

    assert len(fake.responses.calls) == 1
    assert [e.status for e in ledger.entries_for_proposal(13)] == ["released"]
    assert await ledger.proposal_spend_usd(13) == 0.0
