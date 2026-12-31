"""Shared AsyncOpenAI client using the Responses API and Structured Outputs.

All LLM tasks (text extraction, vision extraction/seal verification, and review) go through
this single gateway. Model names are read exclusively from Settings with no hardcoding and
no automatic fallback to another model.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

from openai import (APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI,
                    AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError,
                    RateLimitError, UnprocessableEntityError)
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
ModelKind = Literal["text", "vision", "review"]
ImageDetail = Literal["low", "high", "auto"]
ReservationStatus = Literal["reserved", "committed", "released", "uncertain"]

# Conservative upper-bound input token estimates for pre-request budget reservation.
_PROMPT_OVERHEAD_TOKENS = 256
_IMAGE_TOKENS_BY_DETAIL: dict[str, int] = {
    "low": 512,
    "high": 2048,
    "auto": 2048,
}
_NON_RETRYABLE_ERRORS = (
    AuthenticationError,
    PermissionDeniedError,
    BadRequestError,
    NotFoundError,
    UnprocessableEntityError,
)


@dataclass(frozen=True)
class ImageInput:
    """Binary image passed to the Responses API as an `input_image` content part."""

    data: bytes
    media_type: str = "image/png"
    detail: ImageDetail = "high"

    def to_content_part(self) -> dict[str, str]:
        encoded = base64.b64encode(self.data).decode("ascii")
        return {
            "type": "input_image",
            "image_url": f"data:{self.media_type};base64,{encoded}",
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TokenUsage:
    """Actual token usage returned by the Responses API (`input_tokens` includes images)."""

    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    cached_input_tokens: int | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class BudgetReservation:
    """Handle representing one atomic pre-request budget reservation."""

    reservation_id: str
    proposal_id: int
    document_id: int | None
    stage: str
    model: str
    reserved_cost_usd: float


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    """Parsed Structured Output plus billing and metadata."""

    parsed: T
    model: str
    stage: str
    usage: TokenUsage
    reservation_id: str
    attempts: int
    latency_ms: float


@dataclass
class LedgerEntry:
    reservation_id: str
    proposal_id: int
    document_id: int | None
    stage: str
    model: str
    status: ReservationStatus
    reserved_cost_usd: float
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    reason: str = ""

    @property
    def effective_cost_usd(self) -> float:
        if self.status == "released":
            return 0.0
        if self.status == "committed":
            return self.estimated_cost_usd if self.estimated_cost_usd is not None else 0.0
        # Both "reserved" (in-flight) and "uncertain" (ambiguous timeout) count conservatively.
        return self.reserved_cost_usd


@runtime_checkable
class BudgetLedger(Protocol):
    """Injectable atomic budget-reservation ledger.

    Phase 9 will provide a PostgreSQL-backed implementation using `llm_usage_logs` and
    transactional row-level locking so multiple worker processes share the same cap safely.
    """

    async def reserve(
        self,
        *,
        proposal_id: int,
        document_id: int | None,
        stage: str,
        model: str,
        reserved_cost_usd: float,
        max_budget_usd: float,
    ) -> BudgetReservation: ...

    async def commit(self, reservation: BudgetReservation, usage: TokenUsage) -> None: ...

    async def release(self, reservation: BudgetReservation, *, reason: str = "") -> None: ...

    async def mark_uncertain(self, reservation: BudgetReservation, *, reason: str = "") -> None: ...

    async def proposal_spend_usd(self, proposal_id: int) -> float: ...


class InMemoryBudgetLedger:
    """Single-process asyncio-locked budget ledger for Phase 2 and unit tests.

    WARNING: This implementation is NOT multi-process safe. For multi-process or
    distributed deployments, inject a PostgreSQL-backed `BudgetLedger` (Phase 9).
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._entries: dict[str, LedgerEntry] = {}

    def _effective_total(self, proposal_id: int) -> float:
        return sum(
            entry.effective_cost_usd
            for entry in self._entries.values()
            if entry.proposal_id == proposal_id
        )

    def entries_for_proposal(self, proposal_id: int) -> list[LedgerEntry]:
        return [e for e in self._entries.values() if e.proposal_id == proposal_id]

    async def proposal_spend_usd(self, proposal_id: int) -> float:
        async with self._lock:
            return self._effective_total(proposal_id)

    async def reserve(
        self,
        *,
        proposal_id: int,
        document_id: int | None,
        stage: str,
        model: str,
        reserved_cost_usd: float,
        max_budget_usd: float,
    ) -> BudgetReservation:
        _require_finite_positive_budget(max_budget_usd)
        if not math.isfinite(reserved_cost_usd) or reserved_cost_usd < 0:
            raise LLMProcessingError("Estimated request cost must be a finite non-negative number")

        async with self._lock:
            current = self._effective_total(proposal_id)
            if current + reserved_cost_usd > max_budget_usd + 1e-12:
                raise LLMBudgetExceededError(
                    f"Proposal {proposal_id} LLM budget exceeded: "
                    f"current=${current:.6f} + reserve=${reserved_cost_usd:.6f} "
                    f"> limit=${max_budget_usd:.6f}"
                )
            reservation_id = uuid.uuid4().hex
            self._entries[reservation_id] = LedgerEntry(
                reservation_id=reservation_id,
                proposal_id=proposal_id,
                document_id=document_id,
                stage=stage,
                model=model,
                status="reserved",
                reserved_cost_usd=reserved_cost_usd,
            )
            return BudgetReservation(
                reservation_id=reservation_id,
                proposal_id=proposal_id,
                document_id=document_id,
                stage=stage,
                model=model,
                reserved_cost_usd=reserved_cost_usd,
            )

    async def commit(self, reservation: BudgetReservation, usage: TokenUsage) -> None:
        async with self._lock:
            entry = self._require_entry(reservation.reservation_id)
            entry.status = "committed"
            entry.input_tokens = usage.input_tokens
            entry.cached_input_tokens = usage.cached_input_tokens
            entry.output_tokens = usage.output_tokens
            entry.estimated_cost_usd = usage.estimated_cost_usd

    async def release(self, reservation: BudgetReservation, *, reason: str = "") -> None:
        async with self._lock:
            entry = self._require_entry(reservation.reservation_id)
            if entry.status == "reserved":
                entry.status = "released"
                entry.reason = reason

    async def mark_uncertain(self, reservation: BudgetReservation, *, reason: str = "") -> None:
        async with self._lock:
            entry = self._require_entry(reservation.reservation_id)
            if entry.status == "reserved":
                entry.status = "uncertain"
                entry.reason = reason

    def _require_entry(self, reservation_id: str) -> LedgerEntry:
        try:
            return self._entries[reservation_id]
        except KeyError as exc:
            raise LLMProcessingError(f"Unknown budget reservation: {reservation_id}") from exc


def _require_finite_positive_budget(value: float | None) -> float:
    if value is None or not math.isfinite(value) or value <= 0:
        raise LLMBudgetExceededError(
            "MAX_LLM_COST_PER_PROPOSAL_USD must be a finite positive number"
        )
    return value


def compute_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_rate_per_1m: float,
    output_rate_per_1m: float,
) -> float:
    """Compute request cost in USD from token counts (input_tokens includes image tokens)."""
    return (
        (input_tokens * input_rate_per_1m / 1_000_000.0)
        + (output_tokens * output_rate_per_1m / 1_000_000.0)
    )


def estimate_upper_bound_cost_usd(
    *,
    system_prompt: str,
    user_text: str,
    images: Sequence[ImageInput],
    max_output_tokens: int,
    input_rate_per_1m: float,
    output_rate_per_1m: float,
    schema: type[BaseModel] | None = None,
) -> float:
    """Conservative upper-bound cost estimate used for pre-request budget reservation.

    Uses UTF-8 byte length for text and Structured Output schema (safely over-approximating
    token count), generous per-image token bounds by `detail`, framing overhead, and the
    full `max_output_tokens`.
    """
    schema_bytes = len(json.dumps(schema.model_json_schema()).encode("utf-8")) if schema else 0
    text_upper_tokens = (
        len(system_prompt.encode("utf-8"))
        + len(user_text.encode("utf-8"))
        + schema_bytes
    )
    image_upper_tokens = sum(
        _IMAGE_TOKENS_BY_DETAIL.get(img.detail, _IMAGE_TOKENS_BY_DETAIL["high"])
        for img in images
    )
    reserved_input_tokens = _PROMPT_OVERHEAD_TOKENS + text_upper_tokens + image_upper_tokens
    return compute_cost_usd(
        input_tokens=reserved_input_tokens,
        output_tokens=max_output_tokens,
        input_rate_per_1m=input_rate_per_1m,
        output_rate_per_1m=output_rate_per_1m,
    )


def _extract_usage(response: Any, settings: Settings) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        raise LLMProcessingError("OpenAI Responses API response did not include usage metrics")
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    details = getattr(usage, "input_tokens_details", None)
    cached_raw = getattr(details, "cached_tokens", None) if details is not None else None
    cached_input_tokens = int(cached_raw) if cached_raw is not None else None
    cost_usd = compute_cost_usd(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_rate_per_1m=settings.openai_input_cost_per_1m_usd,
        output_rate_per_1m=settings.openai_output_cost_per_1m_usd,
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost_usd,
        cached_input_tokens=cached_input_tokens,
    )


def _build_user_content(user_text: str, images: Sequence[ImageInput]) -> list[dict[str, str]]:
    parts: list[dict[str, str]] = [{"type": "input_text", "text": user_text}]
    for image in images:
        parts.append(image.to_content_part())
    return parts


class OpenAIClient:
    """Shared AsyncOpenAI client enforcing Responses API, concurrency, retries, and budgets."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        ledger: BudgetLedger | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 60.0,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.ledger: BudgetLedger = ledger or InMemoryBudgetLedger()
        self._semaphore = asyncio.Semaphore(self.settings.llm_concurrency)
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.settings.openai_api_key.strip():
                raise LLMProcessingError("OPENAI_API_KEY is not configured")
            # Disable SDK-level retries so our budget ledger owns every physical attempt.
            self._client = AsyncOpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.llm_request_timeout_seconds,
                max_retries=0,
            )
        return self._client

    def _model_for_kind(self, kind: ModelKind) -> str:
        mapping = {
            "text": self.settings.openai_model_text,
            "vision": self.settings.openai_model_vision,
            "review": self.settings.openai_model_review,
        }
        model = mapping[kind].strip()
        if not model:
            raise LLMProcessingError(f"Configured model for '{kind}' must not be empty")
        return model

    def _backoff_delay(self, attempt: int, error: Exception | None = None) -> float:
        cap = min(self._max_backoff_seconds, self._base_backoff_seconds * (2 ** (attempt - 1)))
        delay = cap * (0.5 + self._rng.random() * 0.5)
        if error is not None and isinstance(error, RateLimitError):
            resp = getattr(error, "response", None)
            headers = getattr(resp, "headers", None)
            retry_after_raw = headers.get("retry-after") if headers is not None else None
            if retry_after_raw:
                try:
                    retry_after = float(retry_after_raw)
                    if math.isfinite(retry_after) and retry_after > 0:
                        return min(self._max_backoff_seconds, max(delay, retry_after))
                except ValueError:
                    pass
        return delay

    async def extract_structured_text(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_text: str,
        schema: type[T],
        proposal_id: int,
        document_id: int | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult[T]:
        return await self._call_structured(
            model_kind="text",
            stage=stage,
            system_prompt=system_prompt,
            user_text=user_text,
            images=(),
            schema=schema,
            proposal_id=proposal_id,
            document_id=document_id,
            max_output_tokens=max_output_tokens,
        )

    async def extract_structured_vision(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_text: str,
        images: Sequence[ImageInput],
        schema: type[T],
        proposal_id: int,
        document_id: int | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult[T]:
        if not images:
            raise ValueError("extract_structured_vision requires at least one image")
        return await self._call_structured(
            model_kind="vision",
            stage=stage,
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            schema=schema,
            proposal_id=proposal_id,
            document_id=document_id,
            max_output_tokens=max_output_tokens,
        )

    async def review_structured(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_text: str,
        schema: type[T],
        proposal_id: int,
        images: Sequence[ImageInput] = (),
        document_id: int | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult[T]:
        return await self._call_structured(
            model_kind="review",
            stage=stage,
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            schema=schema,
            proposal_id=proposal_id,
            document_id=document_id,
            max_output_tokens=max_output_tokens,
        )

    async def _call_structured(
        self,
        *,
        model_kind: ModelKind,
        stage: str,
        system_prompt: str,
        user_text: str,
        images: Sequence[ImageInput],
        schema: type[T],
        proposal_id: int,
        document_id: int | None,
        max_output_tokens: int | None,
    ) -> LLMResult[T]:
        model = self._model_for_kind(model_kind)
        output_limit = (
            max_output_tokens
            if max_output_tokens is not None
            else self.settings.llm_max_output_tokens
        )
        if output_limit <= 0:
            raise ValueError("max_output_tokens must be positive")
        max_budget = _require_finite_positive_budget(self.settings.max_llm_cost_per_proposal_usd)
        reserved_cost = estimate_upper_bound_cost_usd(
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            max_output_tokens=output_limit,
            input_rate_per_1m=self.settings.openai_input_cost_per_1m_usd,
            output_rate_per_1m=self.settings.openai_output_cost_per_1m_usd,
            schema=schema,
        )
        content_parts = _build_user_content(user_text, images)
        client = self._get_client()
        max_attempts = self.settings.llm_max_retries + 1

        async with self._semaphore:
            last_error: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                # Reserve atomically before every physical API attempt.
                reservation = await self.ledger.reserve(
                    proposal_id=proposal_id,
                    document_id=document_id,
                    stage=stage,
                    model=model,
                    reserved_cost_usd=reserved_cost,
                    max_budget_usd=max_budget,
                )
                started = time.perf_counter()
                try:
                    response = await client.responses.parse(
                        model=model,
                        instructions=system_prompt,
                        input=[{"role": "user", "content": content_parts}],
                        text_format=schema,
                        max_output_tokens=output_limit,
                    )
                except _NON_RETRYABLE_ERRORS as exc:
                    await self.ledger.release(reservation, reason=type(exc).__name__)
                    log.error(
                        "LLM non-retryable error stage=%s model=%s proposal_id=%s "
                        "document_id=%s attempt=%s error_type=%s status_code=%s",
                        stage, model, proposal_id, document_id, attempt,
                        type(exc).__name__, getattr(exc, "status_code", None),
                    )
                    raise LLMProcessingError(
                        f"OpenAI request failed ({type(exc).__name__})"
                    ) from exc
                except APITimeoutError as exc:
                    # Provider may have executed and billed the request before timeout.
                    await self.ledger.mark_uncertain(reservation, reason=type(exc).__name__)
                    last_error = exc
                    log.warning(
                        "LLM timeout (reservation marked uncertain) stage=%s model=%s "
                        "proposal_id=%s document_id=%s attempt=%s",
                        stage, model, proposal_id, document_id, attempt,
                    )
                except (RateLimitError, APIConnectionError) as exc:
                    await self.ledger.release(reservation, reason=type(exc).__name__)
                    last_error = exc
                    log.warning(
                        "LLM transient error stage=%s model=%s proposal_id=%s "
                        "document_id=%s attempt=%s error_type=%s status_code=%s",
                        stage, model, proposal_id, document_id, attempt,
                        type(exc).__name__, getattr(exc, "status_code", None),
                    )
                except APIStatusError as exc:
                    status_code = getattr(exc, "status_code", None)
                    await self.ledger.release(reservation, reason=f"HTTP_{status_code}")
                    if status_code is None or status_code < 500:
                        log.error(
                            "LLM non-retryable HTTP error stage=%s model=%s proposal_id=%s "
                            "document_id=%s attempt=%s status_code=%s",
                            stage, model, proposal_id, document_id, attempt, status_code,
                        )
                        raise LLMProcessingError(
                            f"OpenAI request failed (HTTP {status_code})"
                        ) from exc
                    last_error = exc
                    log.warning(
                        "LLM server error stage=%s model=%s proposal_id=%s "
                        "document_id=%s attempt=%s status_code=%s",
                        stage, model, proposal_id, document_id, attempt, status_code,
                    )
                except asyncio.CancelledError:
                    await self.ledger.mark_uncertain(reservation, reason="CancelledError")
                    raise
                except Exception as exc:
                    await self.ledger.release(reservation, reason=type(exc).__name__)
                    log.error(
                        "LLM unexpected error stage=%s model=%s proposal_id=%s "
                        "document_id=%s attempt=%s error_type=%s",
                        stage, model, proposal_id, document_id, attempt, type(exc).__name__,
                    )
                    raise LLMProcessingError(
                        f"OpenAI request failed ({type(exc).__name__})"
                    ) from exc
                else:
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    try:
                        usage = _extract_usage(response, self.settings)
                    except LLMProcessingError:
                        await self.ledger.mark_uncertain(reservation, reason="missing_usage")
                        raise
                    await self.ledger.commit(reservation, usage)
                    parsed = getattr(response, "output_parsed", None)
                    if parsed is None:
                        log.error(
                            "LLM response missing parsed output stage=%s model=%s "
                            "proposal_id=%s document_id=%s attempt=%s",
                            stage, model, proposal_id, document_id, attempt,
                        )
                        raise LLMProcessingError("OpenAI response did not contain parsed output")
                    if not isinstance(parsed, schema):
                        parsed = schema.model_validate(parsed)
                    log.info(
                        "LLM call completed stage=%s model=%s proposal_id=%s document_id=%s "
                        "attempt=%s input_tokens=%s cached_input_tokens=%s output_tokens=%s "
                        "estimated_cost_usd=%.8f latency_ms=%.1f",
                        stage, model, proposal_id, document_id, attempt,
                        usage.input_tokens, usage.cached_input_tokens, usage.output_tokens,
                        usage.estimated_cost_usd, latency_ms,
                    )
                    return LLMResult(
                        parsed=parsed,
                        model=model,
                        stage=stage,
                        usage=usage,
                        reservation_id=reservation.reservation_id,
                        attempts=attempt,
                        latency_ms=latency_ms,
                    )

                if attempt < max_attempts:
                    await self._sleep(self._backoff_delay(attempt, last_error))

            raise LLMProcessingError(
                f"OpenAI request failed after {max_attempts} attempt(s) "
                f"({type(last_error).__name__})"
            ) from last_error
