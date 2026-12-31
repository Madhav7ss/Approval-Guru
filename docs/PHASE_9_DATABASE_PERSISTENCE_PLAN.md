# Phase 9 Audit & Implementation Plan: PostgreSQL Persistence, BudgetLedger & DocumentCacheStore

> **Status:** Audit & plan only — **no source code, models, migrations, config, tests, or DB tables were modified.**  
> **Baseline:** Alembic revision **`0002`**, **119 passing pytest tests**, Phases 1–8 complete.

---

## 1. Existing Database Architecture Summary

Inspected live PostgreSQL (read-only) and existing SQLAlchemy models/repositories:

- **Alembic revision:** `0002` (`0001_initial_tables.py` → `0002_add_single_window_number.py`).
- **Session management:** [app/database/connection.py](file:///d:/Projects/Approval%20Guru/app/database/connection.py) uses `create_async_engine(..., pool_pre_ping=True)` and `async_sessionmaker(engine, expire_on_commit=False)`.
- **Declarative base:** [app/database/base.py](file:///d:/Projects/Approval%20Guru/app/database/base.py) (`class Base(DeclarativeBase)`).

### Current Tables & Row Counts
| Table | Live Rows | Key Constraints / Notes |
|---|---|---|
| `proposals` | 2 | Unique: `portal_proposal_id`, `proposal_number`. Indexed: `organisation_name`, `proposal_status`, `sector`, `state`, `single_window_number` (added in `0002`). |
| `applicants` | 2 | Unique: `proposal_id` (FK `CASCADE`). Stores portal-displayed `mobile_number` (**display-only; never used for LLM/matching**). |
| `organisations` | 2 | Unique: `proposal_id` (FK `CASCADE`). Stores portal-displayed `mobile_number` / `landline_number` (**display-only; never used for LLM/matching**). |
| `proposal_documents` | 34 | Unique: `(proposal_id, section, document_name, file_name)`. Indexed: `proposal_id`. No SHA-256, version, seal, or LLM page-checkpoint columns yet. |
| `extracted_contacts` | 25 | Unique: `(document_id, normalised_value, page_number)`. **`extraction_method` is `VARCHAR(10)`** — too narrow for `"llm_vision"`? Wait: `"llm_vision"` is exactly 10 chars, leaving zero headroom; widen to `VARCHAR(20)` for safety. No separate initial/300-DPI reading columns yet. |
| `contact_associations` | 25 | Unique: `extracted_contact_id` (1:1). Already has `evidence_text`, `evidence_description`, `verification_status` — **reuse, do not duplicate**. No `validity_status` or seal-link columns yet. |
| `scraping_jobs` | 23 | Stores `job_status`, `search_configuration` (`JSON`), counters, timestamps, `error_message`. |

### Existing Phase 2–8 Persistence Contracts to Satisfy
- **Phase 2 (`BudgetLedger` protocol)** in [openai_client.py](file:///d:/Projects/Approval%20Guru/app/services/openai_client.py#L131-L159): `reserve()`, `commit()`, `release()`, `mark_uncertain()`, `proposal_spend_usd()`. Currently uses single-process `InMemoryBudgetLedger`.
- **Phase 3 (`IdentityBuildResult`)** in [identity_service.py](file:///d:/Projects/Approval%20Guru/app/services/identity_service.py): `ProposalIdentityProfile` + 64-char SHA-256 `profile_hash` + `allowlisted_input` (strictly non-phone).
- **Phase 4 (`DocumentCacheStore` protocol)** in [page_triage_service.py](file:///d:/Projects/Approval%20Guru/app/services/page_triage_service.py#L469-L482): `get_document_entry()`, `put_document_entry()`, `get_association_entry()`, `put_association_entry()`. Currently uses `InMemoryDocumentCacheStore`.
- **Phase 5 (`ExtractedContactRecord`, `DocumentExtractionOutput`)**: `initial_reading_value`, `high_dpi_reading_value`, `readings_agree`, `completed_pages`, `pending_pages`, `failed_pages`, `status` (`analyzed | budget_exceeded | partial_error`).
- **Phase 6 (`ValidatedContact`, `RejectedContact`)**: `name_match_score`, `org_match_score`, `co_applicant_confirmed`, `evidence_verified`, `review_reasons`, `validation_notes`, `original_relation_to_proposal`, `relation_to_proposal`.
- **Phase 7 (`PageSealRecord`, `DocumentSealVerificationOutput`)**: per-page/per-subsection seal results, `has_pdf_sig_field_hint`, `completed_pages`, `pending_pages`, `failed_pages`, `summary_record`, `CRYPTO_DISCLAIMER`.
- **Phase 8 (`ValidityDecision`, `GatedContact`)**: `validity_status` (`valid | needs_review | unverified_no_seal | irrelevant`), `is_document_sealed`, `seal_page_number`, `reasons`, `notes`, `disclaimer`.

---

## 2. Proposed Database Schema

Use a dialect-portable helper in `app/models/` so PostgreSQL gets native **`JSONB`** while SQLite unit tests (`aiosqlite`) keep working:

```python
JSONB_COMPAT = JSON().with_variant(JSONB(), "postgresql")
```

### 2.1 Relationship Overview
```mermaid
erDiagram
    proposals ||--o| applicants : has
    proposals ||--o| organisations : has
    proposals ||--o{ proposal_documents : owns
    proposals ||--o{ extracted_contacts : owns
    proposals ||--o{ llm_usage_logs : tracks_budget
    proposal_documents ||--o{ proposal_documents : cache_source
    proposal_documents ||--o{ document_seal_verifications : has_page_seals
    proposal_documents ||--o{ extracted_contacts : yields
    proposal_documents ||--o{ llm_usage_logs : attributes_cost
    extracted_contacts ||--o| contact_associations : has_decision
    document_cache_entries ||--o{ association_cache_entries : scopes
    proposals ||--o{ document_cache_entries : source_proposal
    proposal_documents ||--o{ document_cache_entries : source_document
    proposals ||--o{ association_cache_entries : source_proposal
    proposal_documents ||--o{ association_cache_entries : source_document
```

### 2.2 Existing Tables to Alter

#### `proposals`
| New Column | Type | Nullable | Default | Index / Constraint | Purpose |
|---|---|---|---|---|---|
| `identity_profile` | `JSONB` (`JSON` on SQLite) | `YES` | `NULL` | — | Cached `ProposalIdentityProfile` (allowlisted non-phone fields only) |
| `identity_profile_hash` | `VARCHAR(64)` | `YES` | `NULL` | `ix_proposals_identity_profile_hash` | Layer B cache scoping key |
| `raw_caf_text` | `TEXT` | `YES` | `NULL` | — | Display/audit copy of **allowlisted non-phone CAF input only** (never raw CAF mobile values) |

*(Note: `proposals.processing_status` is already `VARCHAR(30)` — accepts `"budget_exceeded"` without schema change.)*

#### `proposal_documents`
| New Column | Type | Nullable | Default | Index / Constraint | Purpose |
|---|---|---|---|---|---|
| `file_sha256` | `VARCHAR(64)` | `YES` | `NULL` | `ix_proposal_documents_file_sha256` | Content hash for duplicate detection |
| `document_tier` | `SMALLINT` | `YES` | `NULL` | — | Phase 4 priority tier (`1`, `2`, `3`) |
| `extraction_version` | `VARCHAR(30)` | `YES` | `NULL` | — | Version stamp of last LLM analysis |
| `prompt_version` | `VARCHAR(30)` | `YES` | `NULL` | — | Prompt version stamp |
| `schema_version` | `VARCHAR(30)` | `YES` | `NULL` | — | Schema version stamp |
| `cache_source_document_id` | `INTEGER` | `YES` | `NULL` | FK → `proposal_documents.id` (`ON DELETE SET NULL`) | Audit pointer to original cached source document |
| `cached_identity_profile_hash` | `VARCHAR(64)` | `YES` | `NULL` | — | Identity hash used for the stored associations |
| `completed_pages` | `JSONB` | `YES` | `NULL` | — | List of completed contact-extraction page numbers (resume checkpoint) |
| `pending_pages` | `JSONB` | `YES` | `NULL` | — | List of pending contact-extraction page numbers after `budget_exceeded` |
| `seal_completed_pages` | `JSONB` | `YES` | `NULL` | — | List of completed seal-verification page numbers |
| `seal_pending_pages` | `JSONB` | `YES` | `NULL` | — | List of pending seal-verification page numbers after `budget_exceeded` |
| `has_company_seal` | `BOOLEAN` | `YES` | `NULL` | — | Document-level summary (best record) |
| `has_government_seal` | `BOOLEAN` | `YES` | `NULL` | — | Document-level summary |
| `has_handwritten_signature` | `BOOLEAN` | `YES` | `NULL` | — | Document-level summary |
| `has_digital_signature` | `BOOLEAN` | `YES` | `NULL` | — | Visual appearance only (not cryptographic proof) |
| `has_pdf_sig_field` | `BOOLEAN` | `YES` | `NULL` | — | PyMuPDF `/Sig` field hint only |
| `seal_page_number` | `INTEGER` | `YES` | `NULL` | — | Page number of best summary seal |
| `seal_text` | `TEXT` | `YES` | `NULL` | — | Transcribed stamp text |
| `seal_matches_company` | `BOOLEAN` | `YES` | `NULL` | — | Verified against proposal entities |
| `seal_signatory_name` | `VARCHAR(300)` | `YES` | `NULL` | — | Signatory name from best summary |
| `seal_signatory_designation` | `VARCHAR(200)` | `YES` | `NULL` | — | Signatory designation from best summary |
| `seal_signed_date` | `VARCHAR(40)` | `YES` | `NULL` | — | Signed date string |
| `seal_confidence` | `DOUBLE PRECISION` | `YES` | `NULL` | — | Vision confidence (`0.0–1.0`) |
| `seal_evidence` | `TEXT` | `YES` | `NULL` | — | Visual evidence description |
| `llm_extraction_status` | `VARCHAR(30)` | `YES` | `NULL` | `ix_proposal_documents_llm_extraction_status` | `pending \| in_progress \| analyzed \| budget_exceeded \| skipped \| failed \| partial_error` |

#### `extracted_contacts`
| Change | Type | Nullable | Default | Purpose |
|---|---|---|---|---|
| **Alter** `extraction_method` | `VARCHAR(10)` → `VARCHAR(20)` | `NO` | — | Safe headroom for `"llm_text"`, `"llm_vision"`, `"text"`, `"table"`, `"ocr"` |
| **Add** `initial_reading_value` | `VARCHAR(60)` | `YES` | `NULL` | Initial Vision reading (scanned mobiles) |
| **Add** `high_dpi_reading_value` | `VARCHAR(60)` | `YES` | `NULL` | Separate 300-DPI verification reading |
| **Add** `readings_agree` | `BOOLEAN` | `YES` | `NULL` | `NULL` = not checked, `TRUE` = matched, `FALSE` = conflict (`needs_review`) |
| **Add** `document_sub_section` | `VARCHAR(200)` | `YES` | `NULL` | Sub-letter ID (`sec-1`, `sec-2`, ...) from Phase 4/5 |
| **Add** `evidence_verified` | `BOOLEAN` | `YES` | `NULL` | Phase 6 deterministic evidence verification result |

*(Existing unique constraint `(document_id, normalised_value, page_number)` preserved unchanged — matches Phase 6 deduplication.)*

#### `contact_associations`
| New Column | Type | Nullable | Default | Index / Constraint | Purpose |
|---|---|---|---|---|---|
| `validity_status` | `VARCHAR(30)` | `NO` | `'needs_review'` | `ix_contact_associations_validity_status` | `valid \| needs_review \| unverified_no_seal \| irrelevant` (safe default for legacy 25 rows) |
| `matched_identity_name` | `VARCHAR(300)` | `YES` | `NULL` | — | Verified name/org matched in `ProposalIdentityProfile` |
| `document_sub_section` | `VARCHAR(200)` | `YES` | `NULL` | — | Sub-letter ID used for seal scoping |
| `is_document_sealed` | `BOOLEAN` | `NO` | `FALSE` | `ix_contact_associations_is_document_sealed` | Whether the contact's **own subsection** has a verified seal |
| `seal_page_number` | `INTEGER` | `YES` | `NULL` | — | Page of the verified seal for this contact's subsection |
| `relation_to_proposal` | `VARCHAR(40)` | `YES` | `NULL` | `ix_contact_associations_relation_to_proposal` | Final validated `RelationType` |
| `co_applicant_confirmed` | `BOOLEAN` | `NO` | `FALSE` | — | Explicit co-applicant link verified against profile |
| `name_match_score` | `DOUBLE PRECISION` | `YES` | `NULL` | — | Phase 6 fuzzy name similarity |
| `org_match_score` | `DOUBLE PRECISION` | `YES` | `NULL` | — | Phase 6 fuzzy org similarity |
| `decision_reasons` | `JSONB` | `YES` | `NULL` | — | Structured list of Phase 6/8 reason codes |
| `decision_notes` | `JSONB` | `YES` | `NULL` | — | Structured list of notes (incl. `/Sig` hint caveat) |
| `llm_model` | `VARCHAR(80)` | `YES` | `NULL` | — | Actual model name returned by `OpenAIClient` |
| `llm_reasoning` | `TEXT` | `YES` | `NULL` | — | Model reasoning text |

*(Reuses existing `evidence_text`, `evidence_description`, `verification_status`, `confidence_level`, `confidence_score`, `association_category`. No duplicate `evidence` column added.)*

### 2.3 New Tables to Create

#### `document_seal_verifications` (per-page / per-subsection Phase 7 persistence)
| Column | Type | Nullable | Constraints / Index | Purpose |
|---|---|---|---|---|
| `id` | `INTEGER` | `NO` | PK | Surrogate key |
| `document_id` | `INTEGER` | `NO` | FK → `proposal_documents.id` (`ON DELETE CASCADE`), `ix_doc_seal_verif_document_id` | Owning document |
| `page_number` | `INTEGER` | `NO` | `UNIQUE (document_id, page_number)` | 1-indexed page |
| `sub_section_id` | `VARCHAR(60)` | `YES` | `ix_doc_seal_verif_sub_section_id` | Scoped sub-letter ID |
| `has_company_seal` | `BOOLEAN` | `NO` | Default `FALSE` | Visual company seal |
| `has_government_seal` | `BOOLEAN` | `NO` | Default `FALSE` | Visual government seal |
| `has_handwritten_signature` | `BOOLEAN` | `NO` | Default `FALSE` | Visual handwritten signature |
| `has_digital_signature` | `BOOLEAN` | `NO` | Default `FALSE` | Visual DSC appearance (non-crypto) |
| `has_pdf_sig_field_hint` | `BOOLEAN` | `NO` | Default `FALSE` | AcroForm `/Sig` hint only |
| `seal_text` | `TEXT` | `YES` | — | Transcribed stamp text |
| `seal_matches_company` | `BOOLEAN` | `NO` | Default `FALSE` | LLM org match flag |
| `org_match_verified` | `BOOLEAN` | `NO` | Default `FALSE` | Phase 7 deterministic fuzzy verification |
| `matched_organisation` | `VARCHAR(500)` | `YES` | — | Verified matched org name |
| `signatory_name` | `VARCHAR(300)` | `YES` | — | Extracted signatory name |
| `signatory_designation` | `VARCHAR(200)` | `YES` | — | Extracted signatory designation |
| `signed_date` | `VARCHAR(40)` | `YES` | — | Extracted signed date |
| `confidence` | `DOUBLE PRECISION` | `NO` | — | Vision confidence (`0.0–1.0`) |
| `visual_evidence` | `TEXT` | `NO` | — | Visual evidence text |
| `disclaimer` | `TEXT` | `NO` | — | `CRYPTO_DISCLAIMER` |
| `llm_model` | `VARCHAR(80)` | `YES` | — | Configured model used |
| `created_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Audit timestamp |

#### `llm_usage_logs` (PostgreSQL `BudgetLedger` backing table)
| Column | Type | Nullable | Constraints / Index | Purpose |
|---|---|---|---|---|
| `id` | `INTEGER` | `NO` | PK | Surrogate key |
| `reservation_id` | `VARCHAR(64)` | `NO` | `UNIQUE` | Matches `BudgetReservation.reservation_id` |
| `proposal_id` | `INTEGER` | `NO` | FK → `proposals.id` (`ON DELETE CASCADE`), `ix_llm_usage_logs_proposal_id` | Budget scoping unit |
| `document_id` | `INTEGER` | `YES` | FK → `proposal_documents.id` (`ON DELETE SET NULL`), `ix_llm_usage_logs_document_id` | Optional doc attribution |
| `processing_stage` | `VARCHAR(30)` | `NO` | `ix_llm_usage_logs_stage` | `identity \| contact_text \| contact_vision \| digit_verify_vision \| seal_vision \| review` |
| `model` | `VARCHAR(80)` | `NO` | — | Actual model name from config |
| `status` | `VARCHAR(20)` | `NO` | `ix_llm_usage_logs_status`, CHECK in `('reserved','committed','released','uncertain')` | Atomic reservation lifecycle |
| `reserved_cost_usd` | `DOUBLE PRECISION` | `NO` | — | Conservative upper-bound reservation |
| `input_tokens` | `INTEGER` | `YES` | — | Actual `response.usage.input_tokens` (incl. images) |
| `cached_input_tokens` | `INTEGER` | `YES` | — | Optional `input_tokens_details.cached_tokens` |
| `output_tokens` | `INTEGER` | `YES` | — | Actual `response.usage.output_tokens` |
| `estimated_cost_usd` | `DOUBLE PRECISION` | `YES` | — | Actual reconciled cost in USD |
| `reason` | `VARCHAR(120)` | `YES` | — | Release / uncertain reason code (no PII) |
| `created_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Audit timestamp |
| `updated_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()`, `onupdate=now()` | Last status transition |

Composite index: `ix_llm_usage_logs_proposal_status (proposal_id, status)` for fast budget sum queries.

#### `document_cache_entries` (Layer A — global document-intrinsic cache)
| Column | Type | Nullable | Constraints / Index | Purpose |
|---|---|---|---|---|
| `id` | `INTEGER` | `NO` | PK | Surrogate key |
| `cache_key_digest` | `VARCHAR(64)` | `NO` | `UNIQUE` | `DocumentCacheKey.as_digest()` |
| `file_sha256` | `VARCHAR(64)` | `NO` | `ix_doc_cache_file_sha256` | Raw PDF SHA-256 |
| `extraction_version` | `VARCHAR(30)` | `NO` | — | Version stamp |
| `prompt_version` | `VARCHAR(30)` | `NO` | — | Version stamp |
| `schema_version` | `VARCHAR(30)` | `NO` | — | Version stamp |
| `text_model` | `VARCHAR(80)` | `NO` | — | Model name |
| `vision_model` | `VARCHAR(80)` | `NO` | — | Model name |
| `source_proposal_id` | `INTEGER` | `YES` | FK → `proposals.id` (`ON DELETE SET NULL`) | Audit origin (deleting old proposal won't erase cache!) |
| `source_document_id` | `INTEGER` | `YES` | FK → `proposal_documents.id` (`ON DELETE SET NULL`) | Audit origin (`cache_source_document_id`) |
| `payload` | `JSONB` | `NO` | — | Serialised `triage`, `page_texts`, `raw_contacts`, `page_evidence`, `seal_results` |
| `created_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Audit timestamp |

#### `association_cache_entries` (Layer B — proposal-specific identity association cache)
| Column | Type | Nullable | Constraints / Index | Purpose |
|---|---|---|---|---|
| `id` | `INTEGER` | `NO` | PK | Surrogate key |
| `cache_key_digest` | `VARCHAR(64)` | `NO` | `UNIQUE` | `AssociationCacheKey.as_digest()` |
| `document_cache_id` | `INTEGER` | `NO` | FK → `document_cache_entries.id` (`ON DELETE CASCADE`), `ix_assoc_cache_doc_cache_id` | Links to Layer A entry |
| `identity_profile_hash` | `VARCHAR(64)` | `NO` | `ix_assoc_cache_profile_hash` | Mandatory proposal-specific scope |
| `source_proposal_id` | `INTEGER` | `YES` | FK → `proposals.id` (`ON DELETE SET NULL`) | Audit origin |
| `source_document_id` | `INTEGER` | `YES` | FK → `proposal_documents.id` (`ON DELETE SET NULL`) | Audit origin |
| `payload` | `JSONB` | `NO` | — | Serialised `list[CachedAssociation]` |
| `created_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Audit timestamp |

---

## 3. Migration `0003` Design

File: `alembic/versions/0003_llm_persistence_and_caches.py` (`revision = '0003'`, `down_revision = '0002'`).

- **Upgrade operations (strictly additive & non-destructive):**
  1. Add nullable columns + index to `proposals`.
  2. Add nullable columns + indexes + self-FK to `proposal_documents`.
  3. Widen `extracted_contacts.extraction_method` (`VARCHAR(10)` → `VARCHAR(20)`) using `batch_alter_table` so SQLite tests work cleanly too, and add 5 nullable columns.
  4. Add new columns to `contact_associations` with **safe server defaults** (`validity_status='needs_review'`, `is_document_sealed=false`, `co_applicant_confirmed=false`) so all **25 existing legacy rows** remain valid and are **not** falsely marked `valid`!
  5. Create `document_seal_verifications`, `llm_usage_logs`, `document_cache_entries`, `association_cache_entries` with all indexes and CHECK constraint.
- **Backward compatibility with existing rows:**
  - `proposals` (2 rows): new columns `NULL`.
  - `proposal_documents` (34 rows): new columns `NULL` (`llm_extraction_status` = `NULL`, treated as unanalysed by LLM).
  - `extracted_contacts` (25 rows): existing `extraction_method` values (`text`, `ocr`, `table`) preserved untouched; new reading columns `NULL`.
  - `contact_associations` (25 rows): `validity_status='needs_review'`, `is_document_sealed=false`, `co_applicant_confirmed=false`.
- **Downgrade operations (exact reverse order):**
  1. Drop `association_cache_entries`, `document_cache_entries`, `llm_usage_logs`, `document_seal_verifications`.
  2. Drop added columns/indexes from `contact_associations`.
  3. Drop added columns from `extracted_contacts`; narrow `extraction_method` back to `VARCHAR(10)` (safe because all current values are `<= 10` chars; note: if `"llm_vision"` exists, truncation is avoided by documenting downgrade only after clearing/backing up LLM rows, or keeping narrow safe check).
  4. Drop added columns/indexes/self-FK from `proposal_documents`.
  5. Drop added columns/index from `proposals`.

---

## 4. PostgreSQL `BudgetLedger` Design (`app/repositories/budget_repository.py`)

Implements the exact Phase 2 `BudgetLedger` protocol using **short, dedicated transactions** (never holding a DB lock open during HTTP calls to OpenAI!):

1. **`reserve(...)` (atomic & multi-process safe):**
   - Validate `max_budget_usd` is finite and positive (`_require_finite_positive_budget`).
   - Open short transaction via `async with sessions() as session, session.begin():`:
     - **Lock parent `proposals` row:** `SELECT id FROM proposals WHERE id = :proposal_id FOR UPDATE` (PostgreSQL).  
       *Why lock `proposals` instead of `llm_usage_logs`?* On the very first request for a proposal, zero rows exist in `llm_usage_logs`, so locking `llm_usage_logs` would lock **nothing** and allow concurrent workers to race past the cap! Locking the existing `proposals` row guarantees strict serialisation across all processes from request #1 onward.
     - Query current spend:
       ```sql
       SELECT COALESCE(SUM(
           CASE
               WHEN status = 'committed' THEN COALESCE(estimated_cost_usd, 0)
               WHEN status IN ('reserved', 'uncertain') THEN reserved_cost_usd
               ELSE 0
           END
       ), 0)
       FROM llm_usage_logs
       WHERE proposal_id = :proposal_id
       ```
     - If `current + reserved_cost_usd > max_budget_usd + 1e-12`: rollback & raise `LLMBudgetExceededError` **without** inserting a row.
     - Insert `llm_usage_logs` row with `status='reserved'`, `reserved_cost_usd`, UUID hex `reservation_id`.
     - Commit immediately (lock released **before** network I/O!).
2. **`commit(reservation, usage)`:**
   - Short transaction: `UPDATE llm_usage_logs SET status='committed', input_tokens=..., cached_input_tokens=..., output_tokens=..., estimated_cost_usd=..., updated_at=now() WHERE reservation_id = :rid AND status = 'reserved'`.
   - Idempotent: if already committed, no-op (never double-bills).
3. **`release(reservation, reason)`:**
   - Short transaction: `UPDATE llm_usage_logs SET status='released', reason=..., updated_at=now() WHERE reservation_id = :rid AND status = 'reserved'`.
   - Safe: never releases an already-committed or uncertain row.
4. **`mark_uncertain(reservation, reason)`:**
   - Short transaction: `UPDATE llm_usage_logs SET status='uncertain', reason=..., updated_at=now() WHERE reservation_id = :rid AND status = 'reserved'`.
   - Remains conservatively counted against `proposal_spend_usd()` until manual reconciliation.
5. **Overrun & reconciliation edge case:**
   - If actual cost somehow exceeds `reserved_cost_usd` (rare because reservation is conservative), `commit()` still records **actual** spend faithfully, and the next `reserve()` immediately blocks further requests because `current >= max_budget_usd`.
   - For SQLite unit tests (`aiosqlite`), `SELECT ... FOR UPDATE` is ignored/no-op; wrap with an optional `asyncio.Lock` only on non-PostgreSQL dialects so tests stay deterministic, while PostgreSQL relies strictly on row-level `FOR UPDATE` locking!

---

## 5. PostgreSQL `DocumentCacheStore` Design (`app/repositories/cache_repository.py`)

Implements the exact Phase 4 `DocumentCacheStore` protocol:

- **Layer A (`get_document_entry` / `put_document_entry`):**
  - Looks up `document_cache_entries` by exact `cache_key_digest = key.as_digest()` (which hashes `file_sha256`, `extraction_version`, `prompt_version`, `schema_version`, `text_model`, `vision_model`).
  - Uses PostgreSQL `INSERT ... ON CONFLICT (cache_key_digest) DO NOTHING` (or catch `IntegrityError` fallback for SQLite) so concurrent workers analysing the same PDF never crash on duplicate insert.
  - Serialises `DocumentTriageResult`, `page_texts`, `raw_contacts`, `page_evidence`, `seal_results` into `payload` JSONB via explicit dataclass ↔ dict helpers (no `pickle`!).
- **Layer B (`get_association_entry` / `put_association_entry`):**
  - Looks up `association_cache_entries` by exact `cache_key_digest = key.as_digest()` (hashes Layer A digest + `identity_profile_hash`).
  - `put_association_entry()` resolves (or requires) the parent `document_cache_entries.id` FK before upsert (`ON CONFLICT (cache_key_digest) DO NOTHING`).
  - **Strict isolation:** never returns Layer B rows when `identity_profile_hash` differs; `resolve_document_cache()` already materialises fresh target-FK records and clears `associations=[]` on Layer B miss.
- **Cache invalidation:**
  - Automatic whenever any version stamp (`EXTRACTION_VERSION`, `PROMPT_VERSION`, `SCHEMA_VERSION`), model name, or `identity_profile_hash` changes (produces a different SHA-256 digest; old rows stay auditable and can be pruned explicitly by a maintenance query later if needed).

---

## 6. Repository Implementation & Transaction Boundaries

1. **`app/repositories/proposal_repository.py`** (extend):
   - `save_identity_profile(session, proposal_id, profile, profile_hash, allowlisted_text)`: saves allowlisted non-phone `identity_profile`, `identity_profile_hash`, and `raw_caf_text`.
   - `get_identity_profile(session, proposal_id) -> tuple[ProposalIdentityProfile | None, str | None]`.
   - `set_processing_status(session, proposal_id, status, error_message=None)`: supports `"budget_exceeded"`.
2. **`app/repositories/document_repository.py`** (extend):
   - `update_triage_and_cache_meta(session, document_id, *, file_sha256, tier, has_pdf_sig_field, extraction_version, prompt_version, schema_version, cache_source_document_id, cached_identity_profile_hash)`.
   - `update_page_checkpoints(session, document_id, *, status, completed_pages, pending_pages, seal_completed_pages=None, seal_pending_pages=None, error_message=None)`.
   - `replace_seal_verifications(session, document_id, page_records, summary_record)`: atomic delete+insert of `document_seal_verifications` rows + summary columns on `proposal_documents`.
   - `list_seal_verifications(session, document_id) -> list[DocumentSealVerification]`.
3. **`app/repositories/contact_repository.py`** (extend — keep legacy `replace_for_document()` intact!):
   - Add `replace_gated_for_document(session, proposal_id, document_id, gated_contacts: Sequence[GatedContact])`: deletes previous rows for `document_id` and inserts new `ExtractedContact` + `ContactAssociation` rows atomically within the caller's transaction, persisting initial/300-DPI readings, `readings_agree`, `document_sub_section`, `evidence_verified`, `validity_status`, `matched_identity_name`, `is_document_sealed`, `seal_page_number`, `relation_to_proposal`, `co_applicant_confirmed`, fuzzy scores, `decision_reasons`, `decision_notes`, `llm_model`, `llm_reasoning`.
   - Add optional `validity_status` and `sealed_only` filter params to `search()` (used later by Phase 10 API/exports).
4. **`app/repositories/budget_repository.py`** (new): `PostgresBudgetLedger` (owns its own short transactions via `sessions: async_sessionmaker[AsyncSession]` — does **not** share the caller's long-running session!).
5. **`app/repositories/cache_repository.py`** (new): `PostgresDocumentCacheStore` (short dedicated transactions + clean dataclass JSON serialisation).

---

## 7. Exact Files to Create / Modify (When Approved)

### New Files
- `alembic/versions/0003_llm_persistence_and_caches.py`
- `app/models/llm_usage.py` (`LLMUsageLog`)
- `app/models/document_seal.py` (`DocumentSealVerification`)
- `app/models/llm_cache.py` (`DocumentCacheEntry`, `AssociationCacheEntry`)
- `app/repositories/budget_repository.py` (`PostgresBudgetLedger`)
- `app/repositories/cache_repository.py` (`PostgresDocumentCacheStore`)
- `tests/test_db_persistence.py` (SQLite/PostgreSQL repository, cache, rollback, legacy compatibility tests)
- `tests/test_budget_concurrency_pg.py` (PostgreSQL `FOR UPDATE` concurrency & migration upgrade/downgrade tests — runs against live test schema or dedicated transaction!)

### Modified Files
- `app/models/__init__.py` (export 4 new models)
- `app/models/proposal.py` (3 new columns)
- `app/models/document.py` (new hash/version/checkpoint/seal summary columns)
- `app/models/contact.py` (widen `extraction_method`, add reading/subsection/validity/score/reason columns)
- `app/repositories/proposal_repository.py`
- `app/repositories/document_repository.py`
- `app/repositories/contact_repository.py`
- `docs/UPDATED_LLM_EXTRACTION_IMPLEMENTATION_PLAN.md` (checkbox update after verification)

### Explicitly Untouched
- `app/services/pipeline_service.py`
- CAPTCHA / browser / search files
- Phases 1–8 services (`openai_client.py`, `identity_service.py`, `page_triage_service.py`, `llm_contact_service.py`, `contact_validation_service.py`, `seal_verification_service.py`, `validity_gate_service.py`)
- Phases 10–13 API routes, CSV exports, CLI `analyze`

---

## 8. Risks & Backward-Compatibility Concerns

1. **Legacy rows (`25` `contact_associations`):** defaulting `validity_status='needs_review'` prevents legacy rule-based rows from being misrepresented as seal-verified `valid`.
2. **Existing live DB safety:** Migration `0003` is 100% additive on existing data; we should run `upgrade → downgrade → upgrade` against a **disposable test schema/DB** (never dropping real scraped rows!) or verify cleanly against a backup before touching production data.
3. **Zero-row race condition in `BudgetLedger`:** Mitigated explicitly by locking the parent `proposals` row (`FOR UPDATE`), **not** `llm_usage_logs`.
4. **Holding locks during OpenAI HTTP calls:** Mitigated by keeping `reserve()` / `commit()` / `release()` / `mark_uncertain()` in separate short transactions so DB pool connections are never held across slow LLM requests.
5. **Stale `"reserved"` rows on hard process crash (`SIGKILL`):** A crashed worker cannot call `release()`/`mark_uncertain()`. Document a small reconciliation helper (or SQL query) for rows stuck in `status='reserved'` older than e.g. `2 * LLM_REQUEST_TIMEOUT_SECONDS` (never auto-release — transition to `'uncertain'` conservatively!).
6. **JSONB serialization drift:** Explicitly serialise/deserialise `DocumentTriageResult` / `CachedContactRaw` / `CachedAssociation` with versioned dict helpers and unit tests; never use `pickle`.
7. **FK `ON DELETE` hygiene:** Cache entries use `ON DELETE SET NULL` for `source_proposal_id` / `source_document_id` so deleting a proposal does not erase reusable Layer A entries; meanwhile `llm_usage_logs` uses `ON DELETE CASCADE` on `proposal_id` and `SET NULL` on `document_id`.
8. **CAF mobile isolation:** `proposals.raw_caf_text` stores **only** allowlisted non-phone CAF input; `applicants.mobile_number` / `organisations.mobile_number` remain untouched display-only columns.

---

## 9. Ordered Implementation Steps

1. Add new ORM models (`llm_usage.py`, `document_seal.py`, `llm_cache.py`) and update `proposal.py`, `document.py`, `contact.py`, `__init__.py` using `JSONB_COMPAT`.
2. Write Alembic migration `0003_llm_persistence_and_caches.py` (`down_revision = '0002'`).
3. Extend `proposal_repository.py`, `document_repository.py`, and `contact_repository.py` (preserving all existing methods).
4. Implement `PostgresBudgetLedger` (`budget_repository.py`) with `proposals` row `FOR UPDATE` locking + short transactions.
5. Implement `PostgresDocumentCacheStore` (`cache_repository.py`) with Layer A/B JSON serialisation and conflict-safe inserts.
6. Write unit + PostgreSQL integration tests (migration round-trip on disposable test DB, concurrent multi-session `BudgetLedger` test, cache hit/miss & FK isolation, rollback, existing-row compatibility).
7. Run full pytest suite + apply `alembic upgrade head` on live dev DB once migration round-trip passes.
8. Update Phase 9 checklist in `docs/UPDATED_LLM_EXTRACTION_IMPLEMENTATION_PLAN.md`.

---

## 10. Acceptance Test Plan

| Category | What Is Verified |
|---|---|
| **Migration `0003`** | `upgrade head` from `0002`, `downgrade 0002`, re-`upgrade head` cleanly; all constraints, indexes, CHECK constraint on `llm_usage_logs.status`, and `extraction_method` width verified. |
| **Existing data compatibility** | Pre-existing `proposals`, `proposal_documents`, `extracted_contacts`, `contact_associations` rows survive migration untouched; legacy associations default to `validity_status='needs_review'`, `is_document_sealed=false`. |
| **Repository CRUD** | Save/load `identity_profile` + hash; triage metadata + `completed_pages`/`pending_pages` checkpoints; `replace_seal_verifications` + summary fields; `replace_gated_for_document` persisting separate initial/300-DPI readings, `readings_agree`, `validity_status`, `decision_reasons`, `decision_notes`. |
| **Budget concurrency (`PostgresBudgetLedger`)** | Parallel `reserve()` calls from separate `AsyncSession`s (simulating multiple workers) against the **same `proposal_id` starting with 0 log rows** cannot exceed `max_budget_usd`; `commit()` reconciles actual image+text usage; `release()` frees non-billed failure; `mark_uncertain()` stays counted against budget; idempotent double-commit/release. |
| **Cache hit/miss (`PostgresDocumentCacheStore`)** | Layer A global reuse across proposals on matching key; Layer A invalidation on version/model change; Layer B hit only when `identity_profile_hash` matches; Layer B miss returns `associations=[]`; duplicate concurrent `put_*` is conflict-safe; target `proposal_id`/`document_id` FKs preserved. |
| **Transaction rollback** | Error mid-`replace_gated_for_document()` or mid-`replace_seal_verifications()` leaves prior DB state intact (no partial/orphan rows). |
| **Full regression** | All 119 existing pytest tests continue to pass untouched. |
