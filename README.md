# PARIVESH Environmental Clearance extraction

Extracts public EC proposal data from parivesh.nic.in: search results, CAF company and applicant
details, Part B documents, and the mobile numbers / emails in those PDFs, each with a category,
confidence level and the supporting text.

## Setup (Windows PowerShell, from the project folder)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium

Copy-Item .env.example .env      # then set POSTGRES_PASSWORD, the same password in DATABASE_URL, and API_KEY
docker compose up -d             # PostgreSQL on localhost:5439
alembic upgrade head

# OCR for scanned PDFs (without it those documents are marked "needs_ocr")
winget install UB-Mannheim.TesseractOCR
```

## Scrape

```powershell
# Search flow: a browser opens with the filters filled in. Type the CAPTCHA, click Search.
python scripts\scrape.py search --sector "INFRA-2" --year 2026 --proposal-status ACCEPTED --max 5

# One known proposal (no search, so no CAPTCHA)
python scripts\scrape.py proposal "https://parivesh.nic.in/newupgrade/#/trackYourProposal/proposal-details?proposalId=SIA%2FTN%2FINFRA2%2F593645%2F2026&proposal=1243545537"

# Rewrite data\export\contacts.csv from the database
python scripts\scrape.py export
```

Filters: `--clearance-type --issuing-authority --state --sector --year --proposal-status
--proposal-type --activity --start-date --end-date --text`. Values are the option texts shown on
the portal; a wrong value prints the valid ones. `--max 0` processes all results.

Re-running is safe: completed proposals and extracted documents are skipped. Documents marked
`needs_ocr` or failed are retried the next time the proposal is processed (use `--refresh`).

## API

```powershell
python run_api.py                # http://127.0.0.1:8000/docs  (do not use uvicorn --reload)
$h = @{ "X-API-Key" = "<API_KEY from .env>" }
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/scraping/start -Headers $h -ContentType "application/json" -Body '{"filters":{"sector":"INFRA-2"},"max_proposals":2}'
Invoke-RestMethod http://127.0.0.1:8000/api/scraping/1/status -Headers $h
Invoke-RestMethod "http://127.0.0.1:8000/api/contacts?category=Applicant%20Contact" -Headers $h
```

The job continues by itself once results appear. Send `"auto_continue": false` to make it wait
for `POST /api/scraping/{id}/continue`.

## Tests

```powershell
pytest
```

## How the portal behaves (checked 30-12-2026)

| Step | What happens | Selector / request |
|---|---|---|
| Advanced Search | Angular form | button "Show Advance Search", `[formcontrolname=...]` |
| Results | table + Material paginator; proposal number opens a new tab | `th` "Proposal No.", `button.mat-paginator-navigation-next` |
| Detail | "View Proposal" is a link | `#/report/ec?proposalId=...` |
| CAF / Part B | tabs | `a.nav-link` |
| Preview | XHR, then blob URL in an iframe inside a modal (no new tab) | `GET /dms/okm/downloadDocument?...&uuid=...` |

The paginator selectors come from the site's page template and have not yet been exercised.

## Reading the contact results

| Level | Meaning |
|---|---|
| High | The CAF applicant or a labelled role is printed within two lines, or the email equals the CAF email |
| Medium | Name or role further away, or only the masked CAF digits / company domain match |
| Low | No supporting context ("Unknown Association") |

The association is rule based. Check `evidence` before acting on a row; table layouts and scanned
pages can put a name next to someone else's number.

## Data handling

- The CAPTCHA is typed by you. Nothing solves or skips it.
- The CAF page shows mobile numbers masked (`xxxxxx6498`). The scraper keeps them masked, although
  the page's background responses contain the full digits.
- Proposals are processed one at a time with a delay (`REQUEST_DELAY_SECONDS`).
- `data\` (PDFs, CSV) and `.env` hold personal data and secrets; both are git-ignored. Delete what
  you no longer need, and check the portal terms and the DPDP Act before contacting anyone.

## Status

| Area | State |
|---|---|
| Setup, database, migration, API, tests | Done |
| Detail, CAF, Part B, Preview, PDF text, contacts, association | Run against a live proposal |
| Advanced Search filters | Selectors checked live |
| CAPTCHA wait, result rows, opening a proposal | Run once live |
| Pagination past the first page | Written, not yet exercised |
| OCR | Needs Tesseract installed |
| Testing across several proposals | Remaining |
