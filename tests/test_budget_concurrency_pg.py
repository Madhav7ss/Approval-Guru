"""PostgreSQL integration tests run ONLY against a disposable temporary database.

Never modifies the live configured database! Creates `parivesh_phase9_test_<pid>`,
runs Alembic `0002 -> 0003 -> 0002 -> 0003`, tests true `FOR UPDATE` multi-session
concurrency and legacy-row preservation, and always drops the disposable database.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.core.exceptions import LLMBudgetExceededError
from app.models import LLMUsageLog
from app.repositories import proposal_repository
from app.repositories.budget_repository import PostgresBudgetLedger

ROOT = Path(__file__).resolve().parents[1]


def _swap_db_name(url: str, new_db: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{new_db}", parts.query, parts.fragment))


def _asyncpg_dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


def _run_alembic(db_url: str, *args: str) -> None:
    env = {**os.environ, "DATABASE_URL": db_url}
    res = subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"alembic {' '.join(args)} failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")


async def test_migration_0003_roundtrip_legacy_data_and_pg_budget_concurrency():
    live_url = get_settings().database_url
    if not live_url.startswith("postgresql"):
        pytest.skip("PostgreSQL not configured")

    admin_dsn = _asyncpg_dsn(_swap_db_name(live_url, "postgres"))
    temp_db = f"parivesh_phase9_test_{os.getpid()}"
    temp_url = _swap_db_name(live_url, temp_db)

    try:
        admin_conn = await asyncpg.connect(admin_dsn, timeout=5)
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    try:
        await admin_conn.execute(f'DROP DATABASE IF EXISTS "{temp_db}"')
        await admin_conn.execute(f'CREATE DATABASE "{temp_db}"')
        await admin_conn.close()

        # 1. Start at 0002 and seed legacy rows matching live schema.
        await asyncio.to_thread(_run_alembic, temp_url, "upgrade", "0002")
        engine = create_async_engine(temp_url)
        try:
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as session, session.begin():
                pid = (
                    await session.execute(
                        text(
                            "INSERT INTO proposals (portal_proposal_id, proposal_number, single_window_number, processing_status) "
                            "VALUES ('1248679860', 'SIA/TN/INFRA2/599498/2026', 'SW/301579/2026', 'completed') RETURNING id"
                        )
                    )
                ).scalar_one()
                did = (
                    await session.execute(
                        text(
                            "INSERT INTO proposal_documents (proposal_id, section, document_name, file_name, extraction_status) "
                            f"VALUES ({pid}, 'Other', '1', '12 noc.pdf', 'extracted') RETURNING id"
                        )
                    )
                ).scalar_one()
                cid = (
                    await session.execute(
                        text(
                            "INSERT INTO extracted_contacts (proposal_id, document_id, contact_value, normalised_value, contact_type, page_number, char_start, char_end, surrounding_text, extraction_method) "
                            f"VALUES ({pid}, {did}, '9862730900', '+919862730900', 'mobile', 1, 0, 10, 'ctx', 'ocr') RETURNING id"
                        )
                    )
                ).scalar_one()
                await session.execute(
                    text(
                        "INSERT INTO contact_associations (extracted_contact_id, association_category, confidence_level, confidence_score, evidence_description, evidence_text, verification_status) "
                        f"VALUES ({cid}, 'Unknown Association', 'Low', 0.2, 'legacy', 'legacy', 'unverified')"
                    )
                )

            # 2. Upgrade to 0003 and verify legacy rows survive with safe defaults.
            await asyncio.to_thread(_run_alembic, temp_url, "upgrade", "0003")
            async with sessions() as session:
                row = (
                    await session.execute(
                        text(
                            "SELECT ec.extraction_method, ca.validity_status, ca.is_document_sealed, ca.co_applicant_confirmed "
                            "FROM extracted_contacts ec JOIN contact_associations ca ON ca.extracted_contact_id = ec.id"
                        )
                    )
                ).one()
                assert row == ("ocr", "needs_review", False, False)

                col_len = (
                    await session.execute(
                        text(
                            "SELECT character_maximum_length FROM information_schema.columns "
                            "WHERE table_name='extracted_contacts' AND column_name='extraction_method'"
                        )
                    )
                ).scalar_one()
                assert col_len == 20

            # 3. Verify PostgreSQL FOR UPDATE concurrent reservations from 0 log rows.
            ledger = PostgresBudgetLedger(sessions)
            results = await asyncio.gather(
                *[
                    ledger.reserve(
                        proposal_id=pid,
                        document_id=did,
                        stage="contact_vision",
                        model="gpt-6-luna",
                        reserved_cost_usd=0.04,
                        max_budget_usd=0.09,
                    )
                    for _ in range(5)
                ],
                return_exceptions=True,
            )
            ok = [r for r in results if not isinstance(r, Exception)]
            blocked = [r for r in results if isinstance(r, LLMBudgetExceededError)]
            assert len(ok) == 2
            assert len(blocked) == 3

            # Verify CHECK constraint on PostgreSQL.
            with pytest.raises(IntegrityError):
                async with sessions() as session, session.begin():
                    session.add(
                        LLMUsageLog(
                            reservation_id="pg-bad-status",
                            proposal_id=pid,
                            processing_stage="identity",
                            model="gpt-6-luna",
                            status="bogus",
                            reserved_cost_usd=0.01,
                        )
                    )

            # 4. Downgrade back to 0002 (verifying legacy rows survive) then re-upgrade 0003.
            await asyncio.to_thread(_run_alembic, temp_url, "downgrade", "0002")
            async with sessions() as session:
                cnt = (await session.execute(text("SELECT count(*) FROM contact_associations"))).scalar_one()
                assert cnt == 1
            await asyncio.to_thread(_run_alembic, temp_url, "upgrade", "0003")
        finally:
            await engine.dispose()
    finally:
        cleanup = await asyncpg.connect(admin_dsn, timeout=5)
        try:
            await cleanup.execute(
                f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                f"WHERE datname = '{temp_db}' AND pid <> pg_backend_pid()"
            )
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{temp_db}"')
        finally:
            await cleanup.close()
