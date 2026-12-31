# Phase 12 Readiness Audit & Implementation Plan: Offline `analyze` CLI & Pilot Evaluation

> **Status:** Audit & plan only — **no source code modified, live database untouched at Alembic `0002`, zero OpenAI API calls made.**  
> **Baseline:** **131 passing pytest tests** (Phases 1–11 complete).

---

## 1. Live Environment Readiness Audit

| Check | Status | Finding |
|---|---|---|
| **Alembic revision** | Ready (needs approval to upgrade) | Live DB is at **`0002`**; single linear head is **`0003 (head)`**. |
| **PostgreSQL version** | Compatible | `PostgreSQL 17.12 on x86_64-pc-linux-musl` (`postgres:17-alpine`, Docker service `db`). Already verified `0002 → 0003 → 0002 → 0003` on a disposable DB in this exact server! |
| **Database size** | Tiny / fast backup | **`8,518 kB` (`~8.5 MB`)** |
| **Backup tool** | Available via Docker | Host has `docker.exe` (no host `pg_dump` binary) → use `docker compose exec -T db pg_dump`. |
| **Proposal #1 (Lincoln)** | PDFs ready | `28` DB rows: **`27` PDFs present**, `1` non-PDF (`.kml`), **`0` missing**. Triage baseline: `814` pages → `46` digital text + `98` capped Vision (`307` deferred), `292` MRC layered pages, `3` duplicate SHA-256 pairs. |
| **Proposal #2 (Valliammai)** | PDFs ready | `6` DB rows: **`6` PDFs present**, **`0` missing**. Triage baseline: `21` pages → `1` digital text + `5` Vision (`0` deferred), `1` MRC layered page (`doc-000.pdf`), `1` duplicate SHA-256 pair (`pfr.pdf`). |
| **`OPENAI_API_KEY`** | **BLOCKER for live pilot** | Currently **MISSING** from `.env` and environment. (`--dry-run` works without it; live pilot requires user to add key to `.env`.) |
| **Model & budget settings** | Defaults ready | All env vars currently fall back to safe `Settings` defaults: `gpt-6-luna` (`text`/`vision`/`review`), `MAX_LLM_COST_PER_PROPOSAL_USD=1.00`, `$0.10` / `$0.50` per 1M tokens, `MAX_VISION_PAGES_PER_DOC=15`, `SEAL_REQUIRED_FOR_VALID=true`, `REQUIRE_SIGNATURE_WITH_SEAL=false`, `STOP_WHEN_APPLICANT_VERIFIED=false`, `LLM_CONCURRENCY=3`. |

### Live Baseline Row Counts (Before Migration `0003`)
| Table | Live Rows |
|---|---|
| `proposals` | 2 |
| `applicants` | 2 |
| `organisations` | 2 |
| `proposal_documents` | 34 |
| `extracted_contacts` | 25 |
| `contact_associations` | 25 |
| `scraping_jobs` | 23 |

---

## 2. Offline `analyze` CLI Design

### 2.1 New Service: `app/services/offline_analysis_service.py`
Keeping offline orchestration in its own clean module avoids touching `pipeline_service.py` (which remains strictly for Phase 13):

1. **Identity Profile Construction (Stage 1 — strict allowlist):**
   - Loads `Proposal`, `Applicant`, `Organisation` from PostgreSQL (already scraped — **no browser needed**).
   - Builds a `CafData` containing **only allowlisted non-phone fields** (explicitly setting `mobile_number=None` and `landline_number=None` so CAF phone values can **never** enter `build_allowlisted_caf_input()` or any LLM prompt!).
   - Reuses persisted `proposals.identity_profile` + `identity_profile_hash` if already present (unless `--refresh`).
   - Otherwise calls `build_identity_profile()` via the shared `OpenAIClient` + `PostgresBudgetLedger` and saves it via `proposal_repository.save_identity_profile()`.
2. **Document Loop (sorted by Phase 4 priority tier: Tier 1 → Tier 2 → Tier 3):**
   - Skips non-PDF rows (`document_type != "pdf"` or missing file, logging status clearly).
   - Skips documents already marked `llm_extraction_status == "analyzed"` unless `--refresh` is passed.
   - Computes `file_sha256` and runs `triage_pdf()` (zero API cost).
   - Checks `resolve_document_cache()` against `PostgresDocumentCacheStore`:
     - **Layer A + Layer B hit:** copies fresh target-FK records immediately (**0 OpenAI calls**), records `cache_source_document_id`, marks `analyzed`.
     - **Layer A hit only** (different `identity_profile_hash`): reuses cached document-intrinsic extractions/seals and avoids re-running Vision/OCR!
     - **Cache miss:** runs Stage 3 (`extract_document_contacts`) → Stage 4 (`verify_document_seals`, scoped to relevant subsections) → Stage 5 (`validate_document_contacts`) → Stage 6 (`evaluate_document_contacts`).
   - **Checkpointing & `budget_exceeded` resume:**
     - Passes persisted `pending_pages` / `seal_pending_pages` when `llm_extraction_status == "budget_exceeded"`.
     - Updates `completed_pages`, `pending_pages`, `seal_completed_pages`, `seal_pending_pages`, and `llm_extraction_status` (`analyzed | budget_exceeded | partial_error | failed`) after each document.
     - Persists contacts (`replace_gated_for_document`), per-page seals (`replace_seal_verifications`), and Layer A/B caches (only when a document finishes `analyzed` cleanly!).
     - Marks `proposals.processing_status = "budget_exceeded"` if the cap is hit so re-running after raising `MAX_LLM_COST_PER_PROPOSAL_USD` seamlessly resumes remaining pages without re-billing completed ones.
   - Respects `STOP_WHEN_APPLICANT_VERIFIED` if explicitly enabled (default `false`).
3. **Summary & Cost Report:**
   - Queries counts per `validity_status` (`valid`, `needs_review`, `unverified_no_seal`, `irrelevant`).
   - Reports `total_docs`, `analyzed_docs`, `cache_hits_layer_a`, `cache_hits_layer_b`, `budget_exceeded_docs`, `skipped_docs`, `failed_docs`.
   - Queries `llm_usage_logs` for total `input_tokens` (incl. image tokens), `cached_input_tokens`, `output_tokens`, `committed` cost, `uncertain` reserved cost, and remaining proposal budget.
   - **Zero PII printed** to stdout/logs (only counts, statuses, doc IDs, token counts, and USD costs!).

### 2.2 CLI Subcommand in `scripts/scrape.py`
```powershell
# Read-only dry-run (ZERO API calls, ZERO DB writes — shows triage plan, duplicates & upper-bound cost estimate)
python scripts\scrape.py analyze --proposal-id 2 --dry-run
python scripts\scrape.py analyze --all --dry-run

# Live pilot (requires migration 0003 + OPENAI_API_KEY in .env)
python scripts\scrape.py analyze --proposal-id 2                  # Valliammai (6 PDFs) first
python scripts\scrape.py analyze --proposal-id 1                  # Lincoln (27 PDFs) second

# Resume after budget_exceeded (default behavior) or force full re-run
python scripts\scrape.py analyze --proposal-id 1 --refresh
python scripts\scrape.py analyze --proposal-id 2 --max-budget 1.00
python scripts\scrape.py analyze --all --export
```

**Flags:**
- `--proposal-id <int>` (repeatable or single) / `--all` (mutually exclusive, required).
- `--dry-run` (read-only: computes SHA-256, triage tiers, MRC counts, duplicate pairs, candidate text/vision/seal pages, and conservative upper-bound cost estimate — **works on `0002` before migrating!**).
- `--refresh` (ignores cached identity/checkpoints for selected proposals; recomputes cleanly).
- `--max-budget <float>` (optional override for `MAX_LLM_COST_PER_PROPOSAL_USD`, validated finite positive).
- `--export` (runs Phase 10 `export()` to write `data/export/contacts.csv` and `data/export/valid_contacts.csv`).

---

## 3. Safe Live Database Migration Procedure (`0002 → 0003`)

> [!IMPORTANT]
> **Do NOT execute until explicitly approved.** Every step is non-destructive and reversible.

### Step 1 — Pre-Migration Backup (Docker `postgres:17-alpine`)
```powershell
New-Item -ItemType Directory -Force data\backups | Out-Null
docker compose exec -T db pg_dump -U parivesh -d parivesh -Fc > data\backups\parivesh_pre_0003.dump
# Verify backup is readable and non-empty
docker compose exec -T db pg_restore -l < data\backups\parivesh_pre_0003.dump | Select-Object -First 25
Get-Item data\backups\parivesh_pre_0003.dump | Select-Object Name, Length, LastWriteTime
```
*(Store backup locally inside git-ignored `data\backups\` — never commit.)*

### Step 2 — Pre-Flight Verification
- Confirm no active scraper/API process is writing to `parivesh`.
- Confirm `.venv\Scripts\alembic.exe current` reports **`0002`**.
- Confirm `.venv\Scripts\alembic.exe heads` reports **`0003 (head)`**.
- Record exact pre-migration counts (`2, 2, 2, 34, 25, 25, 23`).

### Step 3 — Execute Upgrade
```powershell
.venv\Scripts\alembic.exe upgrade head
.venv\Scripts\alembic.exe current   # expect: 0003 (head)
```

### Step 4 — Post-Migration Verification
- Confirm all 7 original table row counts match pre-migration exactly (`2, 2, 2, 34, 25, 25, 23`).
- Confirm all 25 legacy `contact_associations` rows have:
  - `validity_status = 'needs_review'`
  - `is_document_sealed = false`
  - `co_applicant_confirmed = false`
- Confirm `extracted_contacts.extraction_method` is `character varying(20)`.
- Confirm 4 new tables exist and are empty: `document_seal_verifications`, `llm_usage_logs`, `document_cache_entries`, `association_cache_entries`.
- Confirm `proposals.identity_profile` uses `jsonb` on PostgreSQL.

### Step 5 — Rollback & Recovery Plan
- **Option A (clean schema rollback if no new LLM data is needed):**
  ```powershell
  .venv\Scripts\alembic.exe downgrade 0002
  ```
  Preserves all 7 original tables and legacy rows (already verified on disposable PostgreSQL 17.12).
- **Option B (full disaster restore from backup dump):**
  ```powershell
  docker compose exec -T db pg_restore -U parivesh -d parivesh --clean --if-exists < data\backups\parivesh_pre_0003.dump
  ```
  Restores the exact pre-`0003` database snapshot cleanly.

---

## 4. Pilot Evaluation Protocol

1. **Dry-run first (zero spend):** Run `analyze --all --dry-run` and review upper-bound cost estimates vs `$1.00`/proposal cap.
2. **Pilot Run 1 — Valliammai Society (`proposal_id=2`, 6 PDFs, 21 pages):**
   - Expected checks: duplicate `pfr.pdf` hits cache (Layer A+B); `doc-000.pdf` MRC scan rendered cleanly by PyMuPDF; `N KAMRAJ` mobile (`9962730900` vs `9862730900`) triggers 300-DPI verification; signed-only page 1 stays `needs_review` (not auto-`valid`).
   - Run `analyze --proposal-id 2` a **second time** to verify idempotency (`0` new API calls).
3. **Pilot Run 2 — Lincoln Electric (`proposal_id=1`, 27 PDFs, 814 pages, 292 MRC pages):**
   - Expected checks: all 3 duplicate pairs hit cache (`layout`, `emp`, `conceptual plan`); `MAX_VISION_PAGES_PER_DOC=15` caps large bundles cleanly; verify whether `$1.00` cap completes Tier 1/2 docs or triggers clean resumable `budget_exceeded`.
4. **Manual Ground-Truth Audit (`docs/PILOT_EVALUATION.md`):**
   - Compare every `valid`, `needs_review`, and `unverified_no_seal` contact directly against rendered PDF pages.
   - Record:
     - **Precision / Recall / False positives** (separately for digital & scanned PDFs)
     - **300-DPI digit accuracy** (conflicts caught vs missed)
     - **Seal & signature detection accuracy** (company seal vs govt seal vs signed-only)
     - **Cache savings** (duplicate PDFs skipped, API calls saved)
     - **Token & USD cost per proposal** (incl. image tokens + `uncertain` rows)
     - **Recommendation** for Phase 13 rollout (`gpt-6-luna` sufficiency, budget cap tuning, prompt/threshold adjustments).

---

## 5. Files to Create / Modify (Upon Approval)

- **Create:** `app/services/offline_analysis_service.py`
- **Create:** `tests/test_offline_analysis.py` (mocked OpenAI tests for `dry-run`, tier ordering, cache reuse, `budget_exceeded` resume, summary/cost report, zero PII in stdout/logs, CAF phone exclusion)
- **Modify:** [scripts/scrape.py](file:///d:/Projects/Approval%20Guru/scripts/scrape.py) (add `analyze` subcommand with `--proposal-id`, `--all`, `--dry-run`, `--refresh`, `--max-budget`, `--export`)
- **Create after live pilot:** `docs/PILOT_EVALUATION.md`
- **Do NOT touch:** `pipeline_service.py`, CAPTCHA/browser files, Phases 1–11 behavior (no regressions).

---

## 6. Blockers & Approvals Needed Before Executing Phase 12

1. **Approve implementing `offline_analysis_service.py` + `analyze` CLI + mocked unit tests** (safe to run with `--dry-run` immediately).
2. **Approve backup + live DB migration `0002 → 0003`** (using Step 1–4 above).
3. **Add `OPENAI_API_KEY` to `.env`** before running the live pilot against `gpt-6-luna` (currently missing from `.env`).
4. **Confirm pilot budget cap:** keep `$1.00` per proposal (`MAX_LLM_COST_PER_PROPOSAL_USD=1.00`) for Valliammai and Lincoln.
