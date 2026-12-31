"""PostgreSQL-backed atomic BudgetLedger (Phase 9).

Serialises concurrent reservations across processes/workers by locking the parent
`proposals` row (`SELECT ... FOR UPDATE`) inside a short dedicated transaction BEFORE
summing `llm_usage_logs`. No DB lock is ever held across OpenAI HTTP calls.
"""
from __future__ import annotations

import asyncio
import math
import uuid

from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import LLMBudgetExceededError, LLMProcessingError
from app.models import LLMUsageLog, Proposal
from app.services.openai_client import BudgetReservation, TokenUsage


def _require_finite_positive_budget(value: float | None) -> float:
    if value is None or not math.isfinite(value) or value <= 0:
        raise LLMBudgetExceededError(
            "MAX_LLM_COST_PER_PROPOSAL_USD must be a finite positive number"
        )
    return value


class PostgresBudgetLedger:
    """Multi-process-safe BudgetLedger backed by `llm_usage_logs`."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions
        # SQLite ignores SELECT ... FOR UPDATE; this fallback keeps SQLite tests deterministic
        # while PostgreSQL relies strictly on row-level FOR UPDATE locking.
        self._sqlite_locks: dict[int, asyncio.Lock] = {}

    def _effective_sum_stmt(self, proposal_id: int):
        effective = case(
            (LLMUsageLog.status == "committed", func.coalesce(LLMUsageLog.estimated_cost_usd, 0.0)),
            (LLMUsageLog.status.in_(("reserved", "uncertain")), LLMUsageLog.reserved_cost_usd),
            else_=0.0,
        )
        return select(func.coalesce(func.sum(effective), 0.0)).where(
            LLMUsageLog.proposal_id == proposal_id
        )

    async def proposal_spend_usd(self, proposal_id: int) -> float:
        async with self._sessions() as session:
            total = (await session.execute(self._effective_sum_stmt(proposal_id))).scalar_one()
            return float(total)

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

        async with self._sessions() as session:
            is_sqlite = session.bind is not None and session.bind.dialect.name == "sqlite"
            lock = self._sqlite_locks.setdefault(proposal_id, asyncio.Lock()) if is_sqlite else None
            if lock is not None:
                async with lock:
                    return await self._reserve_in_tx(
                        session, proposal_id, document_id, stage, model,
                        reserved_cost_usd, max_budget_usd, is_sqlite=True,
                    )
            return await self._reserve_in_tx(
                session, proposal_id, document_id, stage, model,
                reserved_cost_usd, max_budget_usd, is_sqlite=False,
            )

    async def _reserve_in_tx(
        self,
        session: AsyncSession,
        proposal_id: int,
        document_id: int | None,
        stage: str,
        model: str,
        reserved_cost_usd: float,
        max_budget_usd: float,
        *,
        is_sqlite: bool,
    ) -> BudgetReservation:
        async with session.begin():
            # Lock the parent proposal row so concurrent workers serialise even when
            # llm_usage_logs has 0 rows for this proposal.
            lock_stmt = select(Proposal.id).where(Proposal.id == proposal_id)
            if not is_sqlite:
                lock_stmt = lock_stmt.with_for_update()
            locked_id = (await session.execute(lock_stmt)).scalar_one_or_none()
            if locked_id is None:
                raise LLMProcessingError(f"Proposal {proposal_id} not found for budget reservation")

            current = float(
                (await session.execute(self._effective_sum_stmt(proposal_id))).scalar_one()
            )
            if current + reserved_cost_usd > max_budget_usd + 1e-12:
                raise LLMBudgetExceededError(
                    f"Proposal {proposal_id} LLM budget exceeded: "
                    f"current=${current:.6f} + reserve=${reserved_cost_usd:.6f} "
                    f"> limit=${max_budget_usd:.6f}"
                )

            reservation_id = uuid.uuid4().hex
            session.add(
                LLMUsageLog(
                    reservation_id=reservation_id,
                    proposal_id=proposal_id,
                    document_id=document_id,
                    processing_stage=stage,
                    model=model,
                    status="reserved",
                    reserved_cost_usd=reserved_cost_usd,
                )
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
        """Idempotently transition `reserved` -> `committed` with actual token usage."""
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(LLMUsageLog)
                .where(
                    LLMUsageLog.reservation_id == reservation.reservation_id,
                    LLMUsageLog.status == "reserved",
                )
                .values(
                    status="committed",
                    input_tokens=usage.input_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    output_tokens=usage.output_tokens,
                    estimated_cost_usd=usage.estimated_cost_usd,
                )
            )

    async def release(self, reservation: BudgetReservation, *, reason: str = "") -> None:
        """Idempotently transition `reserved` -> `released` (non-billed failures only)."""
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(LLMUsageLog)
                .where(
                    LLMUsageLog.reservation_id == reservation.reservation_id,
                    LLMUsageLog.status == "reserved",
                )
                .values(status="released", reason=(reason or None))
            )

    async def mark_uncertain(self, reservation: BudgetReservation, *, reason: str = "") -> None:
        """Idempotently transition `reserved` -> `uncertain` (stays counted against budget)."""
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(LLMUsageLog)
                .where(
                    LLMUsageLog.reservation_id == reservation.reservation_id,
                    LLMUsageLog.status == "reserved",
                )
                .values(status="uncertain", reason=(reason or None))
            )
