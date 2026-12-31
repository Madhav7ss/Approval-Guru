# Updated Implementation Plan: PARIVESH LLM-Powered Contact Extraction & Seal Verification

> **Status:** Planning only — no source code modified yet.  
> **Supersedes:** [llm_seal_verification_architecture.md](file:///C:/Users/madhavan.s/.gemini/antigravity/brain/468fa38d-772b-426a-975a-d0e4ce0e6bf5/llm_seal_verification_architecture.md)  
> **Baseline:** Commit `59fd7e48` + local working-tree updates (`search_service.py` wait fix, Alembic revision `0002` adding `proposals.single_window_number`, 38 passing pytest tests).

---

## 1. Objective

Upgrade the PARIVESH Environmental Clearance (EC) extraction pipeline from brittle regex/Tesseract-only contact association to a **deterministic, resumable, auditable Python pipeline powered by OpenAI Structured Outputs and Vision (`gpt-6-luna` for all LLM tasks initially)**.

The pipeline will:
- Extract proposal and applicant/entity identity profiles from the CAF tab (excluding CAF mobile numbers from all matching).
- Download Part B PDFs (preserving existing browser, portal, and manual-CAPTCHA handling).
- Extract mobile numbers and emails from both **digital text PDFs** and **scanned / layered PDFs** (including `CCITTFaxDecode` MRC scans).
- Identify the associated **person, designation, organisation, and proposal relationship** for each contact.
- Visually detect **company seals, government seals, handwritten signatures, and digital signature appearances** at the **document / sub-letter level**.
- Enforce **deterministic Python validation** and a **Contact Validity Gate** before marking any contact `valid`.
- Persist full evidence, seal metadata, and token/cost usage logs in PostgreSQL, and expose results via FastAPI and CSV exports.

> [!CAUTION]
> **Hard Non-Negotiable Constraints**
> 1. **Zero CAF mobile suffix matching:** Never compare extracted mobile numbers (full or last 4 digits) against CAF mobile numbers anywhere in prompts, schemas, services, repositories, or tests. CAF mobile numbers are default application-level numbers and are **not** valid matching or rejection signals.
> 2. **CAF allowlist for LLM input:** Build CAF identity input strictly from **explicitly allowed non-phone fields** (never a denylist/regex filter over raw CAF text). Never send CAF mobile-number fields or raw CAF mobile values to the LLM.
> 3. **Single configurable model initially:** Use `gpt-6-luna` for every LLM task via `.env` (`OPENAI_MODEL_TEXT`, `OPENAI_MODEL_VISION`, `OPENAI_MODEL_REVIEW`). Do **not** hardcode model names inside services and do **not** introduce automatic model fallback.
> 4. **Responses API + Structured Outputs everywhere:** Use `AsyncOpenAI.responses.parse(..., text_format=Schema)` consistently for text, vision, and review calls (verify installed `openai` SDK version supports `responses.parse`, `input_text`, `input_image`, `text_format`, and `response.output_parsed` in Phase 2).
> 5. **Finite pilot cost cap:** Require a finite positive `MAX_LLM_COST_PER_PROPOSAL_USD` for the initial pilot, checked against cumulative proposal spend **before every API request**.
> 6. **Deterministic pipeline, not an autonomous agent:** All orchestration, triage, retries, caps, caching, validation, and gating live in explicit Python code.
> 7. **No CAPTCHA solving or bypass:** Keep portal CAPTCHA handling strictly manual (note: [pipeline_service.py](file:///d:/Projects/Approval%20Guru/app/services/pipeline_service.py#L138-L150) currently contains leftover debug/OCR CAPTCHA calls that contradict [README.md](file:///d:/Projects/Approval%20Guru/README.md#L79-L84); do not extend them).
> 8. **No raw PII in logs:** Follow [logging.py](file:///d:/Projects/Approval%20Guru/app/core/logging.py) — never log raw mobile numbers or email addresses.

---

## 2. Existing Codebase Audit

### 2.1 Reusable Components (Keep & Extend)
| Area | File(s) | Current Role | Reuse Strategy |
|---|---|---|---|
| Config | [app/core/config.py](file:///d:/Projects/Approval%20Guru/app/core/config.py) | `pydantic-settings` reading `.env` | Extend with OpenAI, triage, seal, and cost settings |
| Logging | [app/core/logging.py](file:///d:/Projects/Approval%20Guru/app/core/logging.py) | JSON formatter, warns against logging PII | Reuse as-is for stage/model/token logs |
| Exceptions | [app/core/exceptions.py](file:///d:/Projects/Approval%20Guru/app/core/exceptions.py) | `ScraperError`, `PortalStructureError`, `DocumentRetrievalError` | Add `LLMProcessingError` / `LLMBudgetExceededError` subclasses |
| Browser & Search | [portal_browser_service.py](file:///d:/Projects/Approval%20Guru/app/services/portal_browser_service.py), [search_service.py](file:///d:/Projects/Approval%20Guru/app/services/search_service.py), [proposal_service.py](file:///d:/Projects/Approval%20Guru/app/services/proposal_service.py) | Playwright lifecycle, filters, `wait_for_results()`, pagination | Preserve untouched (keep CAPTCHA manual) |
| CAF Parser | [caf_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/caf_extraction_service.py) | Extracts header (`single_window_number`, `proposal_number`), `organisation`, `applicant` | Extend to add CAF body `1.4. Project ID (Single Window Number)` fallback and build explicitly allowlisted non-phone CAF input (`build_allowlisted_caf_input()`) |
| Part B Discovery | [part_b_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/part_b_extraction_service.py) | Scrolls and catalogues `app-download-file` items | Reuse as-is |
| PDF Download | [pdf_preview_service.py](file:///d:/Projects/Approval%20Guru/app/services/pdf_preview_service.py) | Clicks Preview, saves `%PDF` bytes under `data/documents/<portal_id>/<doc_id>/doc-NNN.pdf` | Reuse; compute SHA-256 on save |
| PDF Reading | [pdf_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/pdf_extraction_service.py) | PyMuPDF text/tables/image-area detection + Tesseract OCR | Reuse PyMuPDF helpers (text extraction, `_needs_ocr` heuristics, pixmap rendering); keep Tesseract only for `EXTRACTION_MODE=rules` |
| Validators | [app/utils/validators.py](file:///d:/Projects/Approval%20Guru/app/utils/validators.py) | `MOBILE_RE`, `EMAIL_RE`, `NOT_A_PHONE_RE`, `is_table_figures`, `normalise_mobile`, `normalise_email` | Keep format validators; **remove `matches_masked()` from all active logic** |
| Text helpers | [app/utils/text_processing.py](file:///d:/Projects/Approval%20Guru/app/utils/text_processing.py) | `clean`, `name_tokens`, `company_tokens`, `HONORIFICS` | Reuse for deterministic fuzzy name/org validation |
| Repositories | `app/repositories/{proposal,document,applicant,contact}_repository.py` | Async SQLAlchemy upserts & queries | Extend `contact_repository.py`, `document_repository.py`, `proposal_repository.py` |
| API & Auth | [app/api/security.py](file:///d:/Projects/Approval%20Guru/app/api/security.py), `app/api/routes/{scraping,proposals,contacts}.py` | FastAPI + `X-API-Key` | Extend response schemas & add validity/seal filters |
| CLI & Export | [scripts/scrape.py](file:///d:/Projects/Approval%20Guru/scripts/scrape.py) | `search`, `proposal`, `export` + `csv_safe()` | Add `analyze` subcommand + `valid_contacts.csv` export |

### 2.2 Existing Suffix-Matching Logic That Must Be Removed
These exact locations currently compare last four digits against CAF mobile numbers and **must be removed/replaced** during implementation:
- [app/utils/validators.py](file:///d:/Projects/Approval%20Guru/app/utils/validators.py#L60-L65): `matches_masked(number, masked)`
- [app/services/contact_association_service.py](file:///d:/Projects/Approval%20Guru/app/services/contact_association_service.py#L133-L163): `masked_applicant`, `masked_company`, `CafIdentity.applicant_mobile_masked`, `CafIdentity.company_mobile_masked`, `"partial_caf_match"`
- [app/services/pipeline_service.py](file:///d:/Projects/Approval%20Guru/app/services/pipeline_service.py#L38-L41): `identity_from()` passing `a["mobile_number"]` and `o["mobile_number"]`
- [tests/test_contact_association.py](file:///d:/Projects/Approval%20Guru/tests/test_contact_association.py#L43-L47): `test_masked_digits_alone_are_only_medium`
- [tests/test_contact_extraction.py](file:///d:/Projects/Approval%20Guru/tests/test_contact_extraction.py#L30-L34): `test_masked_match`

*(Note: `applicants.mobile_number` and `organisations.mobile_number` may remain in the DB purely as scraped portal display fields, never fed into LLM prompts or matching logic.)*

### 2.3 Findings from Real Downloaded Pilot PDFs
Inspected directly in PostgreSQL and `data/documents/`:

| Proposal | ID | Docs | Key Real-World Findings |
|---|---|---|---|
| **Lincoln Electric** (`SIA/TN/INFRA2/593645/2026`) | `1` (`1243545537`) | 28 | Stuck at `processing` from interrupted run. **12 docs failed with `needs_ocr`** (including `ec compliance_lincoln.pdf` 409 pp / 197 scanned, `lease deed.pdf` 82 pp / 82 scanned, `conceptual plan.pdf` 43 pp / 43 scanned, `covering letter.pdf`, `declaration letter.pdf`, `undertaking letter.pdf`, `letter of authorization ec.pdf`, `adequacy report.pdf`, `fire license 2025.pdf`, consent letters). **Duplicate files** uploaded in both Enclosures & Additional Info: `layout lincoln.pdf`, `emp-lincoln electric.pdf`, `conceptual plan.pdf`. 1 non-PDF (`lincoln expansion project.kml`). |
| **Valliammai Society** (`SIA/TN/INFRA2/599498/2026`) | `2` (`1248679860`) | 6 | **Duplicate file** (`pfr.pdf`, identical SHA-256 `338b14a63028`, uploaded twice as docs 31 & 33). `single_window_number` currently `NULL` (scraped before migration `0002`). **`doc 29` (`12 noc for ground water clearance.pdf`, page 1)** is an **MRC layered scan** (1 `FlateDecode` background + 4 `CCITTFaxDecode` 1-bit stencil mask layers, `text len: 0`, `fonts: []`). PyMuPDF renders all 5 layers properly whereas lightweight viewers hide the text layers. **Verified OCR misread:** the Speed Post receipt prints `9962730900` (Sender: `N KAMRAJ`, matching `Dr. N. Kamaraj, Ph.D, Director (P&D)`), which Tesseract misread as `9862730900` — justifying a **high-DPI crop re-read** for scanned contacts. Also shows a handwritten signature + `"For Valliammai Society / Authorized Signatory"` block without a circular rubber seal on page 1. |

### 2.4 Existing Database Schema Baseline
Alembic is currently at **`0002 (head)`** (`0001_initial_tables.py` + `0002_add_single_window_number.py`).

Existing tables & columns to **reuse (do not duplicate)**:
- `proposals`: `id`, `portal_proposal_id`, `proposal_number`, `single_window_number` (indexed), `project_name`, `organisation_name`, `state`, `district`, `sector`, `issuing_authority`, `proposal_status`, `submission_date`, `detail_url`, `processing_status`, `error_message`, `created_at`, `updated_at`
- `applicants`: `id`, `proposal_id`, `applicant_name`, `designation`, `mobile_number`, `email`, `address`
- `organisations`: `id`, `proposal_id`, `organisation_name`, `address`, `email`, `mobile_number`, `landline_number`
- `proposal_documents`: `id`, `proposal_id`, `section`, `document_name`, `file_name`, `document_type`, `description`, `document_url`, `preview_url`, `file_path`, `extraction_status`, `error_message`, `page_count`, `created_at`
- `extracted_contacts`: `id`, `proposal_id`, `document_id`, `contact_value`, `normalised_value`, `contact_type`, `page_number`, `char_start`, `char_end`, `surrounding_text`, `extraction_method` (**note:** currently `String(10)` — widen to `String(20)` for `"llm_text"` / `"llm_vision"`)
- `contact_associations`: `id`, `extracted_contact_id`, `associated_person_name`, `associated_designation`, `associated_organisation`, `association_category`, `confidence_level`, `confidence_score`, `evidence_description`, `evidence_text`, `verification_status` (**note:** reuse `evidence_text` and `evidence_description` — do **not** add a duplicate `evidence` column)
- `scraping_jobs`: `id`, `job_status`, `search_configuration`, `total_proposals`, `processed_proposals`, `failed_proposals`, `started_at`, `completed_at`, `error_message`

### 2.5 Dependencies & SDK Compatibility Check
[requirements.txt](file:///d:/Projects/Approval%20Guru/requirements.txt) does not yet include the OpenAI SDK. Pin a Responses-API-compatible release (`openai>=1.70` — or latest 1.x/2.x verified during Phase 2 installation).

**Phase 2 SDK compatibility check (must pass before writing extraction services):**
- Confirm `AsyncOpenAI.responses.parse` exists and accepts `model=`, `input=[{"role": "user", "content": [{"type": "input_text", ...}, {"type": "input_image", "image_url": "data:image/png;base64,...", "detail": ...}]}]`, and `text_format=<PydanticModel>`.
- Confirm parsed result is exposed on `response.output_parsed` (handling `None` / refusal / non-final phases cleanly).
- Confirm `response.usage` exposes `input_tokens` (including both prompt text and input image tokens), `output_tokens`, `total_tokens`, and optional `input_tokens_details` (e.g. cached tokens).
- Keep `pymupdf`, `pillow`, `pydantic>=2`, and `pydantic-settings`.

---

## 3. Final Architecture

```mermaid
flowchart TD
    A["CAF Page (allowlisted non-phone fields only)"] --> B["Stage 1: Proposal Identity Profile<br/>(Responses API + GPT-6 Luna Structured Output)<br/>NO CAF mobile numbers"]
    C["Part B PDFs<br/>(versioned SHA-256 cache check)"] --> D["Stage 2: PDF Page Triage<br/>(PyMuPDF, zero API cost)<br/>Tier 1/2/3 + digital vs scanned + sub-letter cues"]

    D -->|"Digital text page"| E["Stage 3A: Text Contact Extraction<br/>(Responses API: OPENAI_MODEL_TEXT)"]
    D -->|"Scanned / MRC image page<br/>(<= cap; low->high sweep for big docs)"| F["Stage 3B: Vision Contact Extraction<br/>(Responses API: OPENAI_MODEL_VISION)<br/>+ 300-DPI check if conf < 0.90 or ambiguous"]
    D -->|"Signature/seal candidate pages<br/>(doc & sub-letter scoped)"| G["Stage 4: Vision Seal & Signature Verifier<br/>(Responses API: OPENAI_MODEL_VISION)<br/>+ PyMuPDF /Sig field hint"]

    B --> E
    B --> F
    B --> G

    E --> H["Stage 5: Deterministic Validation<br/>(normalise, reject dummy/non-phone, text quote check,<br/>fuzzy name/org match, dedupe; NO suffix matching)"]
    F --> H
    G --> I["Stage 6: Contact Validity Gate<br/>(valid | needs_review | unverified_no_seal | irrelevant)"]
    H --> I

    I -->|"Ambiguous cases only<br/>(optional review pass)"| R["Review Pass<br/>(OPENAI_MODEL_REVIEW)"]
    R --> I

    I --> J["PostgreSQL<br/>(proposals, proposal_documents,<br/>extracted_contacts, contact_associations, llm_usage_logs)"]
    J --> K["FastAPI + CSV Exports<br/>(contacts.csv + valid_contacts.csv)"]
```

---

## 4. Environment & Configuration

Add to [app/core/config.py](file:///d:/Projects/Approval%20Guru/app/core/config.py) and [.env.example](file:///d:/Projects/Approval%20Guru/.env.example):

```env
# Existing settings preserved...

# OpenAI configuration (all tasks use gpt-6-luna initially; no hardcoded model names in services)
OPENAI_API_KEY=
OPENAI_MODEL_TEXT=gpt-6-luna
OPENAI_MODEL_VISION=gpt-6-luna
OPENAI_MODEL_REVIEW=gpt-6-luna

# Pipeline mode & seal gate
EXTRACTION_MODE=llm
SEAL_REQUIRED_FOR_VALID=true
REQUIRE_SIGNATURE_WITH_SEAL=false

# Triage, concurrency & cost controls (finite cap required for initial pilot)
MAX_VISION_PAGES_PER_DOC=15
MAX_LLM_COST_PER_PROPOSAL_USD=1.00
STOP_WHEN_APPLICANT_VERIFIED=false
LLM_CONCURRENCY=3

# GPT-6 Luna pricing defaults (USD per 1M tokens; input_tokens includes image input tokens)
OPENAI_INPUT_COST_PER_1M_USD=0.10
OPENAI_OUTPUT_COST_PER_1M_USD=0.50

# Version stamps for safe SHA-256 cache reuse (bump whenever prompts/schemas/logic change)
EXTRACTION_VERSION=v1
PROMPT_VERSION=v1
SCHEMA_VERSION=v1
```

Rules:
- `EXTRACTION_MODE` supports `llm` (default), `rules` (legacy fallback for existing behavior/tests), and `hybrid` (rules pre-filter + LLM extraction/seal check).
- Switching vision model later requires editing only `OPENAI_MODEL_VISION=` in `.env`.
- **Finite pilot cost limit:** `MAX_LLM_COST_PER_PROPOSAL_USD` must be a **finite positive float** (`> 0` and not `NaN`/`inf`) during the initial pilot (`EXTRACTION_MODE=llm` / `analyze` CLI). Startup config validation rejects missing, zero, negative, or non-finite values unless explicitly disabled later post-pilot.
- **Cost formula:** `estimated_cost_usd = (input_tokens * input_rate / 1_000_000) + (output_tokens * output_rate / 1_000_000)` using defaults `$0.10` input / `$0.50` output per 1M tokens. Because OpenAI Responses API `usage.input_tokens` **includes both text and image input tokens**, vision image costs are accounted for automatically.
- `REQUIRE_SIGNATURE_WITH_SEAL=false` (seal alone meets the seal condition when present; see Section 6 Stage 6 for signed letters *without* a circular seal).
- `STOP_WHEN_APPLICANT_VERIFIED=false` (extract all valid contacts across every PDF by default).

---

## 5. Shared OpenAI Client (`app/services/openai_client.py`)

Single gateway for every LLM call across the repository:
- Holds a lazily initialised `AsyncOpenAI` instance configured from `get_settings().openai_api_key`.
- Exposes typed async methods:
  - `extract_structured_text(stage, system_prompt, user_text, schema, *, proposal_id, document_id)` → uses `settings.openai_model_text`.
  - `extract_structured_vision(stage, system_prompt, user_text, images, schema, *, detail="high", proposal_id, document_id)` → uses `settings.openai_model_vision`.
  - `review_structured(stage, system_prompt, user_text, images, schema, *, proposal_id, document_id)` → uses `settings.openai_model_review`.
- Uses the **OpenAI Responses API** (`client.responses.parse(..., text_format=schema)`) consistently for **all** calls — never mixing Chat Completions and Responses API in services.
- Sends multimodal inputs via Responses API content items (`{"type": "input_text", "text": ...}` and `{"type": "input_image", "image_url": "data:image/png;base64,...", "detail": detail}`).
- Extracts structured output strictly from `response.output_parsed` (raises `LLMProcessingError` on refusal, missing output, or schema mismatch).
- Uses `asyncio.Semaphore(settings.llm_concurrency)` to bound parallel API calls.
- Retries transient errors (429 rate limits, 5xx, timeouts, connection errors) with exponential backoff + jitter; fails fast on auth/schema errors.
- **Usage & image-token accounting:** reads `response.usage.input_tokens` (**which includes text + image input tokens**), `response.usage.output_tokens`, and optional `input_tokens_details.cached_tokens`, computes `estimated_cost_usd` using `OPENAI_INPUT_COST_PER_1M_USD` (`0.10`) / `OPENAI_OUTPUT_COST_PER_1M_USD` (`0.50`), and persists every call (including retries that succeeded) into `llm_usage_logs`.
- **Atomic budget reservation & reconciliation (prevents concurrent overruns):**
  - Before **every single API request**, acquire a per-proposal `asyncio.Lock` (or transactional DB lock/counter row for multi-process safety), compute `committed_usd + reserved_usd + estimated_request_usd`, and **atomically reserve** `estimated_request_usd` if the total stays `<= settings.max_llm_cost_per_proposal_usd` (default `$1.00`, configurable via `.env`).
  - If the reservation would exceed the budget, reject immediately with `LLMBudgetExceededError` **without** sending the API call.
  - After each response, atomically **release the reservation and commit the actual cost** computed from `response.usage.input_tokens` (including text + image input tokens) and `response.usage.output_tokens` into `llm_usage_logs`.
  - On failed/non-billed errors (network/auth/4xx before execution), **release the reservation** cleanly so budget is not permanently leaked. (For ambiguous timeouts where billing may have occurred, mark the ledger row `uncertain` for reconciliation.)
  - Persist partial completed work and pending pages with explicit status **`budget_exceeded`** so analysis resumes cleanly after raising `MAX_LLM_COST_PER_PROPOSAL_USD`.
- Logs only `{stage, model, input_tokens, output_tokens, cached_tokens, estimated_cost_usd, latency_ms, proposal_id, document_id}` — **never** prompts, extracted phone numbers, or emails.
- No automatic fallback to a different model.

---

## 6. Detailed Pipeline Stages & Pydantic Schemas

### Stage 1: Proposal Identity Profile (`app/services/identity_service.py`)
1. Collect structured fields from [caf_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/caf_extraction_service.py), adding a CAF body fallback for `1.4. Project ID (Single Window Number)` in case the top header table omits it.
2. **Explicit allowlist for LLM input (never a denylist):** Construct the LLM payload strictly from allowed non-phone CAF fields only:
   - Header / Project fields: `proposal_number`, `single_window_number`, `project_name`, `project_description` (`1.5.`), `project_category`, `proposal_for`, `sector`, `state`, `district`, `submission_date`.
   - Organisation fields: `legal_status`, `organisation_name`, `address`, `email` (**NO** `mobile_number`, **NO** `landline_number`).
   - Applicant / person fields: `applicant_name`, `designation`, `address`, `email` (**NO** `mobile_number`).
   - Any additional explicitly allowlisted non-phone person/organisation heading blocks (e.g., directors, trustees, partners, authorised signatories) — copying only `name`, `designation`, `role`, `organisation`, `email`, and `address` keys.
   - **Never** send `mobile_number` / `phone` / `landline` fields or unparsed raw CAF text containing CAF mobile values to the LLM. If `raw_caf_text` is persisted on `proposals` for debugging, store only the **allowlisted text** (or mark it explicitly as non-LLM display-only and never pass it to `openai_client`).
3. Call `openai_client.extract_structured_text(stage="identity", ...)` (Responses API `responses.parse`) to produce:

```python
class IdentityPerson(BaseModel):
    name: str
    designation: str | None = None
    role_type: Literal["applicant", "director", "authorised_signatory", "trustee_or_partner", "other"]
    source_section: str
    evidence_quote: str

class ProposalIdentityProfile(BaseModel):
    proposal_number: str | None = None
    single_window_number: str | None = None
    company_names: list[str]                    # primary + aliases
    co_applicant_entities: list[str]            # e.g. "M/s. SRM IST"
    parent_organisations: list[str]             # parent trust / society / group
    key_people: list[IdentityPerson]
    known_emails: list[str]                     # CAF emails only (NO mobile numbers)
    source_evidence: list[str]
```

5. Persist to `proposals.identity_profile` (JSONB) and `proposals.raw_caf_text` (Text). Skip LLM call on re-runs if `identity_profile` already exists (unless `--refresh`).

### Stage 2: PDF Page Triage (`app/services/page_triage_service.py`)
Zero-LLM-cost PyMuPDF pass over each PDF:
1. Compute `file_sha256` and separate caching into **two distinct layers**:
   - **Layer A — Global Document-Level Cache (proposal-independent):**
     - Key: `(file_sha256, extraction_version, prompt_version, schema_version, text_model, vision_model)`.
     - Covers **document-intrinsic outputs only**: PDF text extraction, page classification, raw extracted contacts (values, page numbers, initial + 300-DPI readings, raw quotes), sub-letter boundaries, and seal/signature detection results.
     - Safe to reuse globally **across different proposals** when all version stamps and model names match.
   - **Layer B — Proposal-Specific Identity Association Cache:**
     - Key: **Layer A key + `identity_profile_hash`** (SHA-256 of the normalised `ProposalIdentityProfile`).
     - Covers **proposal-dependent outputs**: person-to-proposal associations, `relation_to_proposal`, `matched_identity_name`, and `validity_status`.
     - If Layer A matches **but `identity_profile_hash` differs** (e.g., same PDF uploaded under a different proposal), reuse the cached document-intrinsic extractions + seal results and re-run **only** the lightweight association + validity gate pass for the new proposal.
   - **Preserve DB relationships:** whenever reusing cached results for a duplicate `proposal_documents` row (e.g., `doc 33` reusing `doc 31`, or across proposals), **always insert new `extracted_contacts` and `contact_associations` rows pointing to the target `proposal_id` and `document_id`** (never share FKs across documents), and record `cache_source_document_id` on `proposal_documents` for auditability. If any Layer A version differs, re-analyse cleanly instead of reusing stale results.
2. Classify document priority tier (case-insensitive match on `document_name` + `file_name`):
   - **Tier 1 (High):** Authorization, Undertaking, Declaration, Covering Letter, EDS Reply, Form-1A, Consent, NOC, CTE, CTO, EC Certificate, PFR.
   - **Tier 2 (Medium):** EMP, Conceptual Plan, Adequacy Report, Greenbelt, Presentation, Budgetary Provision.
   - **Tier 3 (Large / Low signal):** Compliance bundles, Lease Deeds, Drawings, Maps (`layout`, `schematic`, `drawing`).
3. Classify every page:
   - `digital_text` — sufficient selectable text and low image area ratio (`page.get_text("text", sort=True)`).
   - `scanned_or_layered` — low text length or high image area ratio (covers MRC `CCITTFaxDecode` scans). Always render via PyMuPDF (`page.get_pixmap(...)`), which composites all stacked image layers reliably.
   - `drawing_only` — vector CAD/map page with no letter/contact cues.
4. Detect **sub-letter / subsection boundaries** inside multi-document bundles (e.g., `Ref:`, `Sub:`, `Date:`, `"To"`, `"Yours faithfully"`, `"For M/s"`, new letterhead headers, or page-level title shifts) and group contiguous pages into candidate `sub_section_id`s so a seal on page 42 never wrongly validates a contact on page 3.
5. Select candidate pages:
   - **Digital text pages:** select for Stage 3A if text contains any email/mobile regex hit, identity keyword (from `company_names`, `co_applicant_entities`, `key_people`), or contact label (`mobile`, `phone`, `contact`, `email`). Select for Stage 4 if page is page 1, last page, subsection-end page, or contains signature/seal keywords (`signatory`, `director`, `seal`, `stamp`, `sd/-`, `yours faithfully`, `for m/s`, `for `).
   - **Scanned PDFs ≤ 5 pages (within `MAX_VISION_PAGES_PER_DOC`):** send **all pages** to Vision.
   - **Scanned PDFs > 5 pages:** send **first 2 + last 2 pages**, then run a **low-detail (`detail="low"`) thumbnail sweep** (up to cap or contact-sheet grid) to spot letters, tables, signatures, and stamps; promote only flagged pages to **`detail="high"`** within `MAX_VISION_PAGES_PER_DOC`.
6. Check PyMuPDF deterministically for embedded PDF digital signature fields (`/Sig` / `/ByteRange` widgets) as an extra `has_pdf_sig_field` signal (noting that presence ≠ cryptographic trust validation).

### Stage 3: Contact Extraction & Identity Matching (`app/services/llm_contact_service.py`)
- **Stage 3A (digital text):** send page text + `ProposalIdentityProfile` JSON to `OPENAI_MODEL_TEXT` via Responses API `responses.parse`.
- **Stage 3B (scanned image):** send rendered PNG (`150–200 DPI`, `detail="high"`) + `ProposalIdentityProfile` JSON to `OPENAI_MODEL_VISION` via Responses API `responses.parse` (`input_image`).
- **300-DPI digit verification trigger (lesson from Valliammai `doc 29`):** automatically trigger a second focused **300-DPI crop/region verification call** on `OPENAI_MODEL_VISION` whenever a scanned mobile number has:
  - `confidence < 0.90`, **OR**
  - `is_visually_ambiguous == True` (e.g., smudged/broken digits, `8`↔`9` / `3`↔`8` / `0`↔`6` uncertainty, small box such as a Speed Post slip or stamp).
- **Separate reading storage & disagreement policy:** store **both** readings independently (`initial_reading_value`, `high_dpi_reading_value`, `readings_agree`).
  - If the two readings **agree** (`readings_agree = True`), proceed with normal validation.
  - If the two readings **disagree** (`readings_agree = False`), **preserve both candidate values**, force `validity_status = "needs_review"`, and **never automatically choose one reading over the other**.

Strict Pydantic schemas:
```python
RelationType = Literal[
    "caf_applicant",
    "director_or_signatory",
    "co_applicant_entity",
    "company_general",
    "project_staff",
    "consultant",
    "government_officer",
    "third_party",
    "unknown",
]

class ExtractedContactLLM(BaseModel):
    raw_value: str
    normalised_value: str
    contact_type: Literal["mobile", "email"]
    associated_person: str | None = None
    designation: str | None = None
    associated_organisation: str | None = None
    relation_to_proposal: RelationType
    matched_identity_name: str | None = None
    evidence_quote: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_visually_ambiguous: bool = False  # triggers 300-DPI verification on scanned pages
    reasoning: str

class PageExtractionResult(BaseModel):
    page_number: int
    document_sub_section: str | None = None
    contacts: list[ExtractedContactLLM]
    has_signature_block: bool
    has_seal_or_stamp: bool
    needs_high_res_seal_check: bool
```

### Stage 4: Seal & Signature Verification (`app/services/seal_verification_service.py`)
- Triggered for every document (or sub-letter group) that contains at least one proposal-related contact (or explicitly requested via audit mode).
- Renders candidate seal/signature pages (last page of doc/sub-letter + pages flagged `has_signature_block`/`has_seal_or_stamp` + keyword-matched pages) at **200 DPI (`detail="high"`)**.
- Calls `OPENAI_MODEL_VISION` with strict Pydantic schema:

```python
class SealVerificationResult(BaseModel):
    page_number: int
    document_sub_section: str | None = None
    has_company_seal: bool
    has_government_seal: bool
    has_handwritten_signature: bool
    has_digital_signature: bool     # visual appearance only (not cryptographic proof)
    seal_text: str | None = None
    seal_matches_company: bool
    signatory_name: str | None = None
    signatory_designation: str | None = None
    signed_date: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    visual_evidence: str
```

- **Document / sub-letter scoping:**
  - Single-letter documents (e.g. 1–6 pages, one cohesive letter): a verified seal on page 2 or 3 validates proposal-related contacts on page 1.
  - Multi-letter bundled PDFs (e.g. 409-page EC compliance): a seal only applies to contacts sharing the same `sub_section_id` (or contiguous letter block). If subsection boundary is uncertain, route to `needs_review` instead of falsely marking `valid`.
- **Important disclaimer stored in evidence:** visual detection confirms *appearance* of a digital signature block, never cryptographic PKCS#7 certificate authenticity.

### Stage 5: Deterministic Validation (`app/services/contact_validation_service.py`)
Python independently verifies every LLM contact (never trusting raw LLM output alone):
1. **Format normalisation & false-positive filtering** via [app/utils/validators.py](file:///d:/Projects/Approval%20Guru/app/utils/validators.py):
   - Mobile → `normalise_mobile()` (`+91XXXXXXXXXX`, rejects landlines, 10-digit repeated/dummy numbers like `1234567890`).
   - Email → `normalise_email()` (lowercased, valid domain, rejects `.png`/`.jpg`/`.pdf`).
2. **Digital text evidence check:** for `digital_text` pages, confirm the normalised email or exact 10 mobile digits (ignoring separators) actually exist in PyMuPDF's extracted page text. Reject hallucinated values.
3. **Scanned image evidence check:** for `scanned_or_layered` pages, verify `evidence_quote` is non-empty, `raw_value` digits match `normalised_value`, and (for ambiguous/low-confidence numbers) run a focused high-DPI re-read.
4. **NO CAF mobile suffix matching:** explicitly verify nowhere in validation do we inspect `applicants.mobile_number` or `organisations.mobile_number`.
5. **Fuzzy name & organisation validation:** reuse `name_tokens()` / `company_tokens()` (plus lightweight token/edit-ratio matching so `N KAMRAJ` matches `Dr. N. Kamaraj, Ph.D` with a reviewable similarity score) against `ProposalIdentityProfile`.
6. **Relationship cross-check:** ensure `matched_identity_name` (when set) actually maps to an entry in `ProposalIdentityProfile`; downgrade unsupported `caf_applicant`/`director_or_signatory` claims.
7. **Deduplication:** keep one record per `(document_id, normalised_value, page_number)` (matching the existing `UniqueConstraint` on `extracted_contacts`).

### Stage 6: Contact Validity Gate (`app/services/validity_gate_service.py`)
Deterministic rule engine computing `validity_status` using config flags:

- `RELEVANT_RELATIONS = {"caf_applicant", "director_or_signatory", "co_applicant_entity", "company_general", "project_staff"}`.
- **Co-applicant eligibility:** `co_applicant_entity` is eligible for **`valid`** when explicitly connected to the proposal (present in `ProposalIdentityProfile.co_applicant_entities` or `parent_organisations`, e.g., `M/s. SRM IST` in `M/s. Valliammai Society & M/s. SRM IST`). Unverified/unlisted external entities remain `needs_review` or `irrelevant`.
- **Default (`SEAL_REQUIRED_FOR_VALID=true`):**
  - `REQUIRE_SIGNATURE_WITH_SEAL=false` by default — a verified `has_company_seal` **or** `has_government_seal` satisfies the seal check without mandating a handwritten/digital signature alongside it. (If `REQUIRE_SIGNATURE_WITH_SEAL=true`, require signature in addition to the seal.)
  - **Signed company letter without a circular seal (e.g., Valliammai Society `doc 29` page 1):** a handwritten signature + printed `"For <Company> / Authorized Signatory"` block **with no detected circular/rubber company seal or government seal** is classified as **`needs_review`** (never automatically promoted to `valid`).
- **When `SEAL_REQUIRED_FOR_VALID=false`:**
  - Seal evidence becomes **optional** (absence of a seal does not by itself block `valid`).
  - **Identity match, verified contact evidence, and relevant proposal relationship remain strictly mandatory** — `irrelevant`, ungrounded, or ambiguous contacts are never promoted to `valid`.
  - Any `readings_agree == False` (disagreeing 300-DPI mobile readings), borderline confidence (`< 0.70`), unconfirmed co-applicant connection, or ambiguous subsection still forces `needs_review`.
  - **Preserved policy for signed letters without a circular seal:** even when `SEAL_REQUIRED_FOR_VALID=false`, a signed `"For <Company> / Authorized Signatory"` letter lacking a circular/government seal remains flagged **`needs_review`** unless explicitly overridden by a separate review decision (it is never silently marked `valid`).

| `validity_status` | Exact Rule |
|---|---|
| `valid` | Relevant relation (incl. explicitly connected `co_applicant_entity`) + confident identity match + verified contact evidence (no 300-DPI disagreement) + *(when `SEAL_REQUIRED_FOR_VALID=true`: verified `has_company_seal` or `has_government_seal` on the same document or sub-letter with confidence ≥ `0.70`; plus signature only if `REQUIRE_SIGNATURE_WITH_SEAL=true`)* |
| `needs_review` | Relevant relation, **and** any of: **signed company letter / `"Authorized Signatory"` block without a circular/government seal**, **disagreeing initial vs. 300-DPI mobile readings (`readings_agree == False`)**, borderline contact/seal confidence (`< 0.70`), ambiguous subsection seal mapping in a large bundle, or co-applicant connection not explicitly confirmed in CAF profile |
| `unverified_no_seal` | Relevant relation + verified contact evidence, `SEAL_REQUIRED_FOR_VALID=true`, **and** no company seal, government seal, or signature block found on the document/sub-letter |
| `irrelevant` | `consultant`, `government_officer`, `third_party`, or `unknown` without relevant proposal relationship |

Optional review pass: for borderline `needs_review` cases, optionally invoke `OPENAI_MODEL_REVIEW` (`gpt-6-luna` initially) via Responses API `responses.parse` with the cropped contact + seal evidence for a structured tie-breaker memo saved to `llm_reasoning` (never silently overriding deterministic evidence checks or promoting an unsealed letter to `valid`).

---

## 7. Database Changes (Alembic Migration `0003`)

Migration file: `alembic/versions/0003_llm_and_seal_verification.py` (`down_revision = '0002'`).

| Table | Action | Columns / Indexes | Notes |
|---|---|---|---|
| `proposals` | Alter | `identity_profile JSONB` (nullable), `identity_profile_hash String(64)` (indexed, nullable), `raw_caf_text TEXT` (nullable — allowlisted non-phone CAF text only; never raw CAF mobile values) | Use SQLAlchemy `postgresql.JSONB().with_variant(JSON(), "sqlite")` so SQLite unit tests still work; `processing_status` also accepts **`budget_exceeded`** |
| `proposal_documents` | Alter | `file_sha256 String(64)` (indexed, nullable), `document_tier SmallInteger` (nullable), `extraction_version String(30)` (nullable), `prompt_version String(30)` (nullable), `schema_version String(30)` (nullable), `cache_source_document_id Integer FK → proposal_documents.id ON DELETE SET NULL` (nullable), `cached_identity_profile_hash String(64)` (nullable), `completed_pages JSON` (nullable), `pending_pages JSON` (nullable), `has_company_seal Boolean` (nullable), `has_government_seal Boolean` (nullable), `has_handwritten_signature Boolean` (nullable), `has_digital_signature Boolean` (nullable), `has_pdf_sig_field Boolean` (nullable), `seal_page_number Integer` (nullable), `seal_text Text` (nullable), `seal_matches_company Boolean` (nullable), `seal_signatory_name String(300)` (nullable), `seal_signatory_designation String(200)` (nullable), `seal_signed_date String(40)` (nullable), `seal_confidence Double` (nullable), `seal_evidence Text` (nullable), `llm_extraction_status String(30)` (indexed, nullable — `pending \| in_progress \| analyzed \| budget_exceeded \| skipped \| failed`) | Reuses existing `extraction_status`, `error_message`, `page_count`, `file_path`; separates global document-level cache (Layer A) from proposal-specific association cache (Layer B) and checkpoints `completed_pages`/`pending_pages` for `budget_exceeded` resume |
| `extracted_contacts` | Alter | Widen `extraction_method` from `String(10)` → `String(20)`; add `initial_reading_value String(60)` (nullable), `high_dpi_reading_value String(60)` (nullable), `readings_agree Boolean` (nullable) | Supports `"llm_text"`, `"llm_vision"`, `"text"`, `"table"`, `"ocr"`; preserves **both** initial and 300-DPI mobile readings independently when they disagree |
| `contact_associations` | Alter | `validity_status String(30)` (indexed, server_default `'needs_review'`), `matched_identity_name String(300)` (nullable), `document_sub_section String(200)` (nullable), `is_document_sealed Boolean` (server_default `'false'`), `seal_page_number Integer` (nullable), `llm_model String(80)` (nullable), `llm_reasoning Text` (nullable) | Reuses existing `evidence_text`, `evidence_description`, `verification_status` (no duplicate `evidence` column) |
| `llm_usage_logs` | Create | `id PK`, `proposal_id FK → proposals.id ON DELETE CASCADE` (indexed), `document_id FK → proposal_documents.id ON DELETE SET NULL` (nullable, indexed), `processing_stage String(30)`, `model String(80)`, `status String(20)` (`reserved \| committed \| released \| uncertain`), `reserved_cost_usd Double`, `input_tokens Integer` (includes image input tokens), `cached_input_tokens Integer` (nullable), `output_tokens Integer`, `estimated_cost_usd Double`, `created_at DateTime(timezone=True) server_default now()`, `updated_at DateTime(timezone=True)` | Supports **atomic budget reservation**, reconciliation against actual usage, release on failure, and full token/image cost audits |

---

## 8. Cost-Control Strategy

1. **Two-layer versioned SHA-256 deduplication:** Layer A reuses document-intrinsic outputs (text, page classification, raw extractions, seals) **globally** when `file_sha256` + `extraction_version` + `prompt_version` + `schema_version` + model names match; Layer B reuses proposal-specific associations only when `identity_profile_hash` also matches — always writing fresh rows under the new `proposal_id`/`document_id` FKs (`layout lincoln.pdf`, `emp-lincoln electric.pdf`, `conceptual plan.pdf`, Valliammai's `pfr.pdf`).
2. **Zero-cost PyMuPDF triage before LLM:** Filters out drawing-only maps, empty pages, and irrelevant boilerplate pages before sending any tokens.
3. **2-pass Vision for large scanned PDFs:** First/last pages + `detail="low"` sweep before promoting hits to `detail="high"`.
4. **Atomic finite pilot budget (`$1.00`):** `MAX_VISION_PAGES_PER_DOC=15` and `MAX_LLM_COST_PER_PROPOSAL_USD=1.00` (configurable via `.env`), enforced via **atomic reservation before every API request** + reconciliation after each response, marking stopped work **`budget_exceeded`** with `completed_pages`/`pending_pages` preserved for resume.
5. **Cached identity profile:** Generated once per proposal (using allowlisted non-phone CAF fields only) and reused for every PDF.
6. **Resumable `llm_extraction_status`:** Completed docs (`analyzed`) are skipped on re-run; only `pending`, `failed`, or `--refresh` docs are processed.
7. **Early stop disabled by default:** `STOP_WHEN_APPLICANT_VERIFIED=false` (extract all valid contacts across every PDF); toggleable to `true` later if cost optimisation is needed.
8. **Offline `analyze` CLI command:** Runs LLM extraction directly against PDFs already in `data/documents/` without browser scraping or CAPTCHAs.
9. **Actual token accounting (including images):** Logs `input_tokens` (text + image input tokens from Responses API `usage.input_tokens`), `cached_input_tokens`, `output_tokens`, and `estimated_cost_usd` using `$0.10` input / `$0.50` output per 1M tokens in `llm_usage_logs`.
10. **Single model baseline:** `gpt-6-luna` everywhere until pilot metrics justify any change.

---

## 9. Phased Implementation Plan

### Phase 1 — Codebase Prep & Removal Plan Confirmation
- **Objective:** Confirm exact baseline, remove leftover `breakpoint()` only when requested, and catalog every CAF suffix-matching reference to eliminate.
- **Files to modify:** None (planning checkpoint; actual removal happens in Phase 6).
- **Files to create:** None (this document).
- **DB changes:** None.
- **Steps:** Review Section 2.2 removal list, resolve Open Questions in Section 12, confirm `openai` SDK compatibility with `gpt-6-luna`.
- **Dependencies:** None.
- **Tests:** Existing baseline: `.venv\Scripts\pytest.exe -v` (38 passing).
- **Completion criteria:** Open questions answered; Phase 2 approved.

### Phase 2 — Configuration, Exceptions & Shared OpenAI Client
- **Objective:** Centralise configuration (incl. GPT-6 Luna pricing & finite pilot cap), custom exceptions, SDK compatibility verification, and the single `AsyncOpenAI` Responses API client.
- **Files to modify:** [requirements.txt](file:///d:/Projects/Approval%20Guru/requirements.txt), [app/core/config.py](file:///d:/Projects/Approval%20Guru/app/core/config.py), [.env.example](file:///d:/Projects/Approval%20Guru/.env.example), [app/core/exceptions.py](file:///d:/Projects/Approval%20Guru/app/core/exceptions.py).
- **Files to create:** `app/services/openai_client.py`, `app/models/llm_usage.py` (or register in Phase 9), `tests/test_openai_client.py`.
- **DB changes:** None yet (log callback + cumulative cost reader stubbed/injected until Phase 9).
- **Steps:**
  1. Add `openai>=1.70` to `requirements.txt` and verify installed SDK supports `AsyncOpenAI.responses.parse`, `input_text`, `input_image`, `text_format`, `output_parsed`, and `usage.input_tokens` / `usage.output_tokens`.
  2. Add all env settings from Section 4 to `Settings` in `app/core/config.py` (defaults: `$0.10` input / `$0.50` output per 1M tokens, finite positive `MAX_LLM_COST_PER_PROPOSAL_USD`, `EXTRACTION_VERSION`/`PROMPT_VERSION`/`SCHEMA_VERSION`).
  3. Add `LLMProcessingError` and `LLMBudgetExceededError` to `app/core/exceptions.py`.
  4. Implement `OpenAIClient` reading model names exclusively from `Settings`, calling `responses.parse` consistently, encoding images as `input_image`, bounding concurrency, retrying 429/5xx, performing **atomic budget reservation before every request** + post-response reconciliation (and release on error), tracking image + text input tokens, and logging without PII.
- **Dependencies:** Phase 1.
- **Tests:** Verify model selection comes from `OPENAI_MODEL_TEXT`, `OPENAI_MODEL_VISION`, `OPENAI_MODEL_REVIEW` env vars; verify `responses.parse` payload format (`input_text`/`input_image`/`text_format`); verify image input tokens counted in cost calculation (`$0.10`/`$0.50` per 1M); verify **concurrent requests cannot exceed `$1.00` cap** via atomic reservation; verify reservation reconciliation on success and release on failure; retry on 429/5xx; fail fast on 401; validate missing/non-positive/infinite pilot cap rejected; no raw phone/email in log output.
- **Completion criteria:** All client unit tests pass with mocked `AsyncOpenAI`; SDK compatibility verified; zero hardcoded model names in services.

### Phase 3 — Proposal Identity Profile
- **Objective:** Build and cache a structured `ProposalIdentityProfile` from **explicitly allowed non-phone CAF fields only** (never sending CAF mobile numbers or raw unparsed CAF mobile values).
- **Files to modify:** [app/services/caf_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/caf_extraction_service.py).
- **Files to create:** `app/schemas/llm_extraction.py` (shared Pydantic schemas for Stages 1/3/4), `app/services/identity_service.py`, `tests/test_identity_service.py`.
- **DB changes:** Uses `proposals.identity_profile`, `proposals.identity_profile_hash`, and allowlisted `proposals.raw_caf_text` (added in Phase 9).
- **Steps:**
  1. Extend `caf_extraction_service.py` to add `1.4. project id (single window number)` fallback and return an explicitly allowlisted non-phone CAF dict (`build_allowlisted_caf_input()`).
  2. Assert no `mobile_number`, `landline_number`, `phone`, or raw mobile-containing rows are ever included in the LLM payload.
  3. Implement `build_identity_profile()` calling `openai_client.extract_structured_text(stage="identity", ...)` (Responses API `responses.parse`) and computing `identity_profile_hash`.
- **Dependencies:** Phase 2.
- **Tests:** Extracts company, co-applicants (`M/s. SRM IST`), directors, Single Window Number, emails; confirms **no CAF mobile-number fields or raw mobile values** ever appear in the constructed LLM prompt/input.
- **Completion criteria:** Mocked tests pass; allowlist strictly enforced and asserted.

### Phase 4 — PDF Page Triage & Versioned SHA-256 Deduplication
- **Objective:** Classify PDFs, deduplicate safely with version checks, and select only relevant pages before any LLM calls.
- **Files to modify:** None (or small helper export in [pdf_extraction_service.py](file:///d:/Projects/Approval%20Guru/app/services/pdf_extraction_service.py) if reusing `_needs_ocr`).
- **Files to create:** `app/services/page_triage_service.py`, `tests/test_page_triage.py`.
- **DB changes:** Uses `proposal_documents.file_sha256`, `document_tier`, `extraction_version`, `prompt_version`, `schema_version`, `cache_source_document_id`, `has_pdf_sig_field` (Phase 9).
- **Steps:**
  1. Implement SHA-256 hashing and **two-layer version-gated lookup** (Layer A global document-intrinsic cache on `file_sha256` + `extraction_version` + `prompt_version` + `schema_version` + models; Layer B proposal-specific association cache adding `identity_profile_hash`), always writing copied rows under target `proposal_id` / `document_id` FKs.
  2. Implement Tier 1 / 2 / 3 classifier.
  3. Implement page classifier (`digital_text`, `scanned_or_layered`, `drawing_only`), subsection boundary detector, and candidate page selector respecting `MAX_VISION_PAGES_PER_DOC`.
  4. Render PNG bytes via PyMuPDF (`dpi=150–200` for normal, `dpi=72–96` for low-detail sweep, `dpi=300` for digit verification crops).
  5. Add PyMuPDF `/Sig` / `/ByteRange` field detector.
- **Dependencies:** Phase 1.
- **Tests:** Tier sorting; digital vs scanned routing (including layered MRC PDF like Valliammai `doc 29`); large-doc capping; subsection splitting; duplicate SHA-256 **reuses** when versions match and **re-runs** when any version (`extraction_version`, `prompt_version`, `schema_version`, or `identity_profile_hash`) changes; copied rows reference new `document_id`/`proposal_id`.
- **Completion criteria:** Triage runs cleanly offline on all 28 Lincoln PDFs + 6 Valliammai PDFs with zero API calls.

### Phase 5 — LLM Contact Extraction (Text + Vision)
- **Objective:** Extract contacts, entity associations, and quotes from triaged pages using `gpt-6-luna` via Responses API `responses.parse`.
- **Files to modify:** None.
- **Files to create:** `app/services/llm_contact_service.py`, `tests/test_llm_contact_service.py`.
- **DB changes:** Uses widened `extracted_contacts.extraction_method` (Phase 9).
- **Steps:**
  1. Implement `extract_contacts_text_page()` using `openai_client.extract_structured_text`.
  2. Implement `extract_contacts_vision_page()` using `openai_client.extract_structured_vision` (and optional `low`→`high` triage sweep for large scanned PDFs).
  3. Trigger **300-DPI digit verification** automatically whenever a scanned mobile number has `confidence < 0.90` **OR** `is_visually_ambiguous == True`, storing `initial_reading_value`, `high_dpi_reading_value`, and `readings_agree` separately; if they disagree, preserve **both** candidates and route to `needs_review` (never auto-select one).
  4. Enforce strict `PageExtractionResult` Pydantic output and preserve `document_sub_section`.
- **Dependencies:** Phases 2, 3, 4.
- **Tests:** Mocked digital extraction, mocked scanned Vision extraction, 300-DPI trigger on `confidence < 0.90`, 300-DPI trigger on `is_visually_ambiguous=True`, no extra call when `confidence >= 0.90` and not ambiguous, **disagreeing readings preserve both values and force `needs_review`**, subsection tagging, empty/negative pages, error handling.
- **Completion criteria:** All unit tests pass; no hardcoded model names.

### Phase 6 — Deterministic Validation & Removal of Suffix Matching
- **Objective:** Independently verify every LLM contact and eliminate all CAF mobile suffix matching.
- **Files to modify:** [app/utils/validators.py](file:///d:/Projects/Approval%20Guru/app/utils/validators.py), [app/services/contact_association_service.py](file:///d:/Projects/Approval%20Guru/app/services/contact_association_service.py), [tests/test_contact_association.py](file:///d:/Projects/Approval%20Guru/tests/test_contact_association.py), [tests/test_contact_extraction.py](file:///d:/Projects/Approval%20Guru/tests/test_contact_extraction.py).
- **Files to create:** `app/services/contact_validation_service.py`, `tests/test_contact_validation.py`.
- **DB changes:** None.
- **Steps:**
  1. Remove `matches_masked()` from `validators.py` (or verify zero callers remain and remove) and delete `masked_applicant` / `masked_company` / `partial_caf_match` from `contact_association_service.py`.
  2. Update `test_contact_association.py` and `test_contact_extraction.py` to remove suffix-match assertions and add a test confirming a mobile differing from CAF is **not** rejected.
  3. Implement `contact_validation_service.py`: format normalisation, dummy/non-phone rejection, exact digital-text quote check, image-grounded evidence check, fuzzy name matching (e.g. `N KAMRAJ` ↔ `Dr. N. Kamaraj, Ph.D`), org/co-applicant matching, relationship sanity check, and per-page deduplication.
- **Dependencies:** Phases 3, 5.
- **Tests:** Rejects hallucinated numbers on digital PDFs; accepts valid mobile differing from CAF; fuzzy-matches shortened names; filters dummy numbers (`1234567890`); deduplicates `(document_id, normalised_value, page_number)`.
- **Completion criteria:** `rg -n "matches_masked|partial_caf_match|mobile_masked" app/ tests/` returns zero hits; all tests pass.

### Phase 7 — Seal & Signature Verification
- **Objective:** Visually verify company seals, government seals, handwritten signatures, and digital signature appearances at the document / sub-letter level.
- **Files to modify:** None.
- **Files to create:** `app/services/seal_verification_service.py`, `tests/test_seal_verification.py`.
- **DB changes:** Uses seal columns on `proposal_documents` (Phase 9).
- **Steps:**
  1. Select signature/seal candidate pages per document or sub-letter group.
  2. Render at 200 DPI (`detail="high"`) and call `openai_client.extract_structured_vision(stage="seal_vision", ...)`.
  3. Record `SealVerificationResult` per sub-letter group (and aggregate best verified summary onto `proposal_documents`).
  4. Combine with deterministic PyMuPDF `has_pdf_sig_field` note (never claiming cryptographic verification).
- **Dependencies:** Phases 2, 4.
- **Tests:** Company seal detected on page 3 validates contact on page 1 of the same letter; seal in Letter A of a bundled PDF does **not** validate contact in Letter B; `"Authorized Signatory"` without stamp follows configured rule.
- **Completion criteria:** Mocked tests cover single-letter, multi-page, and multi-letter bundle cases.

### Phase 8 — Contact Validity Gate
- **Objective:** Assign final `validity_status` deterministically using extraction, validation, and seal evidence.
- **Files to modify:** None.
- **Files to create:** `app/services/validity_gate_service.py`, `tests/test_validity_gate.py`.
- **DB changes:** Uses `contact_associations.validity_status`, `is_document_sealed`, `seal_page_number` (Phase 9).
- **Steps:**
  1. Implement gate function consuming validated contacts, subsection seal map, `SEAL_REQUIRED_FOR_VALID`, and `REQUIRE_SIGNATURE_WITH_SEAL`.
  2. Compute `valid`, `needs_review`, `unverified_no_seal`, or `irrelevant` with explicit reason string.
  3. Optional tie-breaker review hook calling `openai_client.review_structured(stage="review", ...)` only for borderline `needs_review` items.
- **Dependencies:** Phases 6, 7.
- **Tests:** Every status transition (`valid`, `needs_review`, `unverified_no_seal`, `irrelevant`) under both `REQUIRE_SIGNATURE_WITH_SEAL=false` and `true`, and `SEAL_REQUIRED_FOR_VALID=true`/`false`.
- **Completion criteria:** 100% branch coverage on validity rules.

### Phase 9 — Database Migration & Repositories
- **Objective:** Add Alembic migration `0003`, update SQLAlchemy models, and extend repositories.
- **Files to modify:** [app/models/__init__.py](file:///d:/Projects/Approval%20Guru/app/models/__init__.py), [app/models/proposal.py](file:///d:/Projects/Approval%20Guru/app/models/proposal.py), [app/models/document.py](file:///d:/Projects/Approval%20Guru/app/models/document.py), [app/models/contact.py](file:///d:/Projects/Approval%20Guru/app/models/contact.py), [app/repositories/contact_repository.py](file:///d:/Projects/Approval%20Guru/app/repositories/contact_repository.py), [app/repositories/document_repository.py](file:///d:/Projects/Approval%20Guru/app/repositories/document_repository.py), [app/repositories/proposal_repository.py](file:///d:/Projects/Approval%20Guru/app/repositories/proposal_repository.py).
- **Files to create:** `app/models/llm_usage.py`, `alembic/versions/0003_llm_and_seal_verification.py`.
- **DB changes:** Full migration specified in Section 7.
- **Steps:**
  1. Add models/columns without duplicating existing columns.
  2. Generate & verify `upgrade()` and `downgrade()` cleanly.
  3. Update `contact_repository.replace_for_document()` to accept LLM/seal/validity fields and add `validity_status` + `is_document_sealed` query filters.
  4. Add `llm_usage_logs` insert & per-proposal cost-sum query.
  5. Add SHA-256 duplicate lookup helper in `document_repository.py`.
- **Dependencies:** Phases 2–8 schemas finalised.
- **Tests:** `alembic upgrade head` → `alembic downgrade -1` → `alembic upgrade head` on PostgreSQL; repository round-trip test.
- **Completion criteria:** DB cleanly at `0003 (head)` and all existing + new repository tests pass.

### Phase 10 — API & CSV Export Updates
- **Objective:** Expose seal/validity/cost fields in FastAPI and CSV exports.
- **Files to modify:** [app/schemas/contact.py](file:///d:/Projects/Approval%20Guru/app/schemas/contact.py), [app/schemas/document.py](file:///d:/Projects/Approval%20Guru/app/schemas/document.py), [app/schemas/proposal.py](file:///d:/Projects/Approval%20Guru/app/schemas/proposal.py), [app/api/routes/contacts.py](file:///d:/Projects/Approval%20Guru/app/api/routes/contacts.py), [scripts/scrape.py](file:///d:/Projects/Approval%20Guru/scripts/scrape.py).
- **Files to create:** `tests/test_api_contacts_validity.py`.
- **DB changes:** None.
- **Steps:**
  1. Add `validity_status`, `matched_identity_name`, `document_sub_section`, `is_document_sealed`, `seal_page_number`, `llm_model`, `llm_reasoning` to `AssociationOut`.
  2. Add seal fields + `llm_extraction_status` to `DocumentOut` (and `identity_profile` to `ProposalDetail`).
  3. Add `?validity_status=` and `?sealed_only=true` filters to `GET /api/contacts`.
  4. Keep `data/export/contacts.csv` (all extracted contacts with new columns + `single_window_number`) and add `data/export/valid_contacts.csv` (filtered to `validity_status == "valid"`).
- **Dependencies:** Phase 9.
- **Tests:** FastAPI endpoint tests for filtering, auth preservation (`X-API-Key`), and formula-safe CSV output (`csv_safe`).
- **Completion criteria:** API schema + CSV export tests pass.

### Phase 11 — Comprehensive Unit & Integration Tests
- **Objective:** Lock in regressions across the entire LLM + seal flow with zero live API cost.
- **Files to modify:** Existing test suite as needed.
- **Files to create:** End-to-end mocked pipeline test (`tests/test_llm_pipeline_integration.py`) covering: identity → triage → digital + Vision extraction → validation → seal verification → validity gate → DB persist → idempotent retry → cost tracking.
- **DB changes:** None (SQLite in-memory/tmp_path fixtures via `aiosqlite`).
- **Steps:** Cover every item listed in Section 10.
- **Dependencies:** Phases 2–10.
- **Tests:** Full `.venv\Scripts\pytest.exe -v`.
- **Completion criteria:** 100% green suite with mocked OpenAI client and zero network calls.

### Phase 12 — Offline Pilot & Cost Evaluation
- **Objective:** Run the pipeline on already-downloaded PDFs with real `OPENAI_API_KEY` and `gpt-6-luna`.
- **Files to modify:** [scripts/scrape.py](file:///d:/Projects/Approval%20Guru/scripts/scrape.py) (add `analyze` subcommand: `python scripts/scrape.py analyze --proposal-id 1` / `--all` / `--refresh`).
- **Files to create:** Pilot evaluation notes (`docs/PILOT_EVALUATION.md`, created after run).
- **DB changes:** Real data populated in `llm_usage_logs` and seal/validity columns for proposals #1 and #2.
- **Steps:**
  1. Run `analyze` on **Valliammai Society** (`proposal_id=2`, 6 docs) first (smallest cost, includes layered MRC scan `doc 29`).
  2. Run `analyze` on **Lincoln Electric** (`proposal_id=1`, 28 docs incl. 12 scanned + 409-page bundle + 3 duplicate PDFs).
  3. Manually inspect every `valid`, `needs_review`, and `unverified_no_seal` contact against the rendered PDF pages.
  4. Record precision, recall, false positives, digit accuracy, seal detection accuracy, duplicate savings, tokens, and USD cost per proposal.
- **Dependencies:** Phases 9–11 + user-supplied `OPENAI_API_KEY`.
- **Tests:** Manual ground-truth audit table.
- **Completion criteria:** Accuracy & cost meet team expectations before enabling full scraping.

### Phase 13 — Full Pipeline Integration
- **Objective:** Wire `EXTRACTION_MODE` into `pipeline_service.py` so live search/proposal runs use the LLM pipeline end-to-end.
- **Files to modify:** [app/services/pipeline_service.py](file:///d:/Projects/Approval%20Guru/app/services/pipeline_service.py), [README.md](file:///d:/Projects/Approval%20Guru/README.md).
- **Files to create:** None.
- **DB changes:** None.
- **Steps:**
  1. Branch inside `process_proposal()` on `settings.extraction_mode` (`llm` / `rules` / `hybrid`).
  2. Compute SHA-256 on document download; support `STOP_WHEN_APPLICANT_VERIFIED`.
  3. Ensure manual CAPTCHA flow remains unchanged and document `analyze` CLI + `.env` vars in `README.md`.
- **Dependencies:** Phase 12 pilot sign-off.
- **Tests:** Full pytest suite + controlled live single-proposal test (`scripts/scrape.py proposal ...`).
- **Completion criteria:** End-to-end pipeline works for both `search` and `proposal` modes; resumable & idempotent on restart.

---

## 10. Testing Strategy

All automated tests mock `OpenAIClient` (zero API cost):

| Test Focus | Test File | Key Assertions |
|---|---|---|
| Model config & Responses API | `test_openai_client.py` | Reads `OPENAI_MODEL_TEXT`, `OPENAI_MODEL_VISION`, `OPENAI_MODEL_REVIEW`; uses `responses.parse` (`input_text`/`input_image`/`text_format`); no hardcoded model names |
| Retries, image tokens & atomic budget | `test_openai_client.py` | Backoff on 429/5xx, image + text `input_tokens` billed at `$0.10`/`$0.50` per 1M, **concurrent atomic reservations** prevent overspend past `$1.00`, reconciliation on success / release on failure, `budget_exceeded` preserves `completed_pages` + `pending_pages`, PII not logged |
| Identity profile (allowlist) | `test_identity_service.py` | Allowlisted non-phone CAF fields only; captures companies, co-applicants, directors, emails, SW number; zero CAF mobile fields/values in prompt |
| Page triage & 2-layer cache | `test_page_triage.py` | Tier 1/2/3 ranking, digital vs scanned/MRC routing, `MAX_VISION_PAGES_PER_DOC`, Layer A global doc-intrinsic cache vs Layer B proposal-specific `identity_profile_hash` cache with preserved FKs |
| Digital contact extraction | `test_llm_contact_service.py` | Structured output parsing via `responses.parse`, subsection tagging |
| Scanned contact extraction | `test_llm_contact_service.py` | `input_image` payload encoding, 300-DPI trigger on `confidence < 0.90` or `is_visually_ambiguous=True`, **both readings stored separately** and disagreement forces `needs_review` (never auto-selects) |
| Mobile & email validation | `test_contact_validation.py` | Normalisation, dummy/non-phone filter, **no CAF suffix matching** |
| Evidence & hallucination guard | `test_contact_validation.py` | Rejects LLM-invented digits missing from digital page text |
| Fuzzy contact association | `test_contact_validation.py` | Matches `N KAMRAJ` ↔ `Dr. N. Kamaraj, Ph.D`; co-applicant eligible when in CAF profile; rejects unsupported claims |
| Seal & signature detection | `test_seal_verification.py` | Company seal, govt seal, handwritten sig, digital sig appearance (with non-crypto caveat) |
| Subsection seal scoping | `test_seal_verification.py` | Contact p.1 + seal p.2 (same letter) = sealed; Letter A seal ≠ Letter B contact |
| Validity gate | `test_validity_gate.py` | Signed company letter without circular seal → `needs_review` under both `SEAL_REQUIRED_FOR_VALID=true` and `false`; `SEAL_REQUIRED_FOR_VALID=false` keeps identity/evidence/relationship mandatory; `REQUIRE_SIGNATURE_WITH_SEAL=false`; co-applicant `valid` when explicitly connected; all 4 statuses tested |
| Idempotent retries, resume & DB | `test_llm_pipeline_integration.py` | Re-running completed doc skips API calls; `budget_exceeded` resumes pending pages after raising cap; failed doc retries cleanly; Layer A/B duplicate SHA-256 copies rows to new `document_id`/`proposal_id` |
| API & CSV exports | `test_api_contacts_validity.py` | Filters, auth intact, `valid_contacts.csv` contains only `valid` rows, `csv_safe` active |

---

## 11. Final Agreed Architectural Decisions

1. **Zero CAF mobile suffix matching** — CAF mobile numbers are never compared, matched, or used to reject extracted mobiles anywhere in the codebase.
2. **Allowlisted CAF identity input** — build LLM CAF input strictly from explicitly allowed non-phone fields; never send CAF mobile-number fields or raw CAF mobile values to the LLM.
3. **Single initial model (`gpt-6-luna`)** for text, vision, and review tasks — no multi-model routing or automatic fallback initially.
4. **GPT-6 Luna pricing defaults:** `$0.10` input / `$0.50` output per 1M tokens, with **image input tokens included** via Responses API `response.usage.input_tokens`.
5. **OpenAI Responses API consistently** — one shared `AsyncOpenAI` client (`app/services/openai_client.py`) using `client.responses.parse(..., text_format=Schema)` with Pydantic Structured Outputs and verified SDK compatibility.
6. **Configurable via `.env`** (`OPENAI_MODEL_TEXT`, `OPENAI_MODEL_VISION`, `OPENAI_MODEL_REVIEW`, `EXTRACTION_MODE`, `SEAL_REQUIRED_FOR_VALID=true`, `REQUIRE_SIGNATURE_WITH_SEAL=false`, `MAX_VISION_PAGES_PER_DOC=15`, `MAX_LLM_COST_PER_PROPOSAL_USD=1.00`, `STOP_WHEN_APPLICANT_VERIFIED=false`, `LLM_CONCURRENCY=3`, pricing & version vars).
7. **Atomic pilot budget (`$1.00`) & resumable `budget_exceeded` status** — `MAX_LLM_COST_PER_PROPOSAL_USD=1.00` (configurable) enforced via **atomic reservation before every API request** and post-response reconciliation (released on failure). Hitting the cap sets explicit status **`budget_exceeded`**, preserving `completed_pages` and `pending_pages` for seamless resume after raising the cap.
8. **Deterministic Python staged pipeline** with Pydantic Structured Outputs (not an autonomous agent).
9. **Two-layer versioned SHA-256 caching** — Layer A reuses document-intrinsic outputs (text, page classification, raw extractions, seal analysis) globally when versions + models match; Layer B requires matching `identity_profile_hash` for person-to-proposal associations — always preserving `proposal_id` / `document_id` FKs.
10. **300-DPI digit verification with separate reading storage** — triggered when scanned mobile `confidence < 0.90` **or** `is_visually_ambiguous == True`; `initial_reading_value` and `high_dpi_reading_value` are stored separately, and disagreements force `needs_review` with both candidates preserved (never auto-selected).
11. **Document / sub-letter level seal verification** (visual detection only; does not claim cryptographic digital-signature authenticity).
12. **Seal & validity policy:**
    - `REQUIRE_SIGNATURE_WITH_SEAL=false` (verified company or government seal satisfies seal check).
    - When `SEAL_REQUIRED_FOR_VALID=false`, seal evidence is optional, while identity match, contact evidence, and relevant relationship remain mandatory.
    - **Signed company letter without a circular seal** (e.g., Valliammai Society `doc 29` page 1) → **`needs_review`** (not automatically `valid`).
    - **Co-applicant entities** (e.g., `M/s. SRM IST`) → **eligible for `valid`** when explicitly connected to the proposal.
    - `STOP_WHEN_APPLICANT_VERIFIED=false` (extract all valid contacts across every PDF).
13. **Reuse existing DB schema** (migration `0003` builds on `0002` with no duplicate columns/tables).
14. **Keep portal CAPTCHA handling strictly manual** (no solving/bypass automation).
15. **Offline pilot on existing downloaded PDFs** (Valliammai 6 docs + Lincoln 28 docs) before full live runs.

---

## 12. Open Questions That Genuinely Need Clarification

1. **Existing `pipeline_service.py` cleanup:** Confirm whether to remove the leftover `breakpoint()` at [pipeline_service.py:138](file:///d:/Projects/Approval%20Guru/app/services/pipeline_service.py#L138) and restore the manual-CAPTCHA wait path during Phase 13.

*(All pricing, pilot budget `$1.00`, two-layer caching, seal/signature rules, co-applicant eligibility, 300-DPI separate-reading rules, and `budget_exceeded` resume policies are now locked.)*

---

## 13. Recommended First Implementation Task

Start with **Phase 2 (Configuration, Exceptions & Shared OpenAI Client)** — specifically:
1. Add `openai>=1.70` to [requirements.txt](file:///d:/Projects/Approval%20Guru/requirements.txt) and verify Responses API `responses.parse` + `input_image` + `usage` compatibility in the venv.
2. Add the Section 4 environment variables (including `$0.10`/`$0.50` pricing defaults, finite `MAX_LLM_COST_PER_PROPOSAL_USD=1.00`, and version stamps) to [app/core/config.py](file:///d:/Projects/Approval%20Guru/app/core/config.py) and [.env.example](file:///d:/Projects/Approval%20Guru/.env.example).
3. Add `LLMProcessingError` / `LLMBudgetExceededError` to [app/core/exceptions.py](file:///d:/Projects/Approval%20Guru/app/core/exceptions.py).
4. Create `app/services/openai_client.py` (Responses API `responses.parse`, pre-request cumulative budget check, image-inclusive token accounting, PII-safe logging) + `tests/test_openai_client.py`.

It has zero impact on the live scraper, unlocks every subsequent stage (Identity, Contact Extraction, Seal Verification), and is immediately unit-testable without spending API credits.

---

## 14. Implementation Progress Checklist

- [x] **Phase 1:** Codebase inspection, audit & updated implementation plan
- [x] **Phase 2:** Configuration, exceptions & shared `OpenAIClient` *(uses injectable `BudgetLedger` with single-process `InMemoryBudgetLedger` default until Phase 9 PostgreSQL-backed ledger)*
- [x] **Phase 3:** Proposal Identity Profile (`caf_extraction_service.py` + `identity_service.py`)
- [x] **Phase 4:** PDF page triage & two-layer SHA-256 deduplication (`page_triage_service.py`) *(uses injectable `DocumentCacheStore` with in-memory default until Phase 9 PostgreSQL-backed adapter)*
- [x] **Phase 5:** LLM contact extraction — text & Vision (`llm_contact_service.py`)
- [x] **Phase 6:** Deterministic validation + **remove all CAF suffix-matching logic** *(note: `pipeline_service.py:38-41` `identity_from()` still passes 7 args to `CafIdentity` and will be updated in Phase 13)*
- [x] **Phase 7:** Vision seal & signature verification (`seal_verification_service.py`)
- [x] **Phase 8:** Contact Validity Gate (`validity_gate_service.py`)
- [x] **Phase 9:** Alembic migration `0003`, models, PostgreSQL `BudgetLedger` & `DocumentCacheStore`, & repository updates *(migration verified on disposable PG DB; live DB intentionally kept at `0002` until rollout)*
- [x] **Phase 10:** FastAPI schemas/filters & CSV exports (`contacts.csv` + `valid_contacts.csv`)
- [x] **Phase 11:** Full unit & integration test suite (mocked OpenAI)
- [ ] **Phase 12:** Offline pilot (`analyze` CLI) on Valliammai (6 docs) & Lincoln (28 docs)
- [ ] **Phase 13:** Full `pipeline_service.py` integration & README update
