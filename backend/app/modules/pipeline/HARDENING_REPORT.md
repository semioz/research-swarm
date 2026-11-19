# Developer 2 final verification and hardening

Date: 20 November 2026 (Europe/Istanbul).

Assessment: **READY for Developer 2 handoff.** The PostgreSQL pipeline path and
existing API contract have been exercised. Semantic Scholar live availability is
quota-dependent. Real embeddings and retrieval remain Developer 3's work.

## PostgreSQL verification

The existing Compose configuration selects `pgvector/pgvector:pg16` and the
existing persistent `pgdata` volume. Both database and API containers were healthy.
No Compose or provider configuration was changed during hardening.

Read-only checks confirmed:

- PostgreSQL 16.16 (`server_version_num=160016`).
- pgvector installed and available: 0.8.7.
- Database Alembic revision `0001`, matching local Alembic head `0001`.
- Running backend `/ready`: database, pgvector and migrations OK;
  paper pipeline `name=arxiv-s2`, `available=true`, `is_mock=false`.
- Local settings also load `ArxivS2PipelineService` through the existing registry.

The host connection at `localhost:5432` rejected the configured role with
`FATAL: role "research" does not exist`. Verification used the API container's
working PostgreSQL connection to the Compose database. No roles, credentials,
ports or database settings were changed.

The standalone `tests/modules/postgres_smoke.py` ran the unchanged FastAPI routes
against actual PostgreSQL and live public paper APIs. The latest local pipeline
Python files were loaded into a separate container process from a temporary
directory; the running server's files and process were unchanged.

Results:

- Exact query: `GRPO reinforcement learning`, arXiv only, limit 5, year from 2024.
- Five real discovery results and `provider.is_mock=false`.
- Fresh paper `2611.23824`, *Evidence-Based Credit Assignment for Search-Augmented
  Language Models*, ingested through the existing endpoint and background task.
- Actual PDF text extracted; paper metadata and **57 chunks** read back from
  PostgreSQL. Job succeeded; paper processing status was `ready`.
- Duplicate ingestion of the same reference twice returned `already_ingested`
  with the same paper ID and unchanged chunk count.
- Chunk pagination at page size 7 covered all sequential indices and unique chunk
  IDs in database order, including the final empty page.
- Retrieval was the existing mock; embedded chunk count was zero.

All verification writes were confined to fresh records in an outer transaction
and rolled back. These checks demonstrate database writes and reads inside the
transaction, not durable test-data commits. Before/after counts were identical:

| Table | Before | After rollback |
| --- | ---: | ---: |
| users | 2 | 2 |
| papers | 1 | 1 |
| paper_chunks | 59 | 59 |
| research_jobs | 1 | 1 |

No existing paper was reprocessed; no migrations, schema resets, table truncation
or project-data deletion occurred. The ordinary PostgreSQL pytest fixtures were
not used because they recreate the public schema.

## Semantic Scholar reliability

`semantic_scholar_client.py` already reads an optional API key supplied from
`ProviderContext.settings.semantic_scholar_api_key`. No key was configured for
this run, and none was added. The adapter preserves absent abstracts, dates,
authors and PDF URLs rather than inventing them. Missing paper lookup is a
`NotFoundError`; missing/inaccessible PDF processing raises `IntegrationError`.

Hardening in the shared HTTP client now:

- Parses `Retry-After` delay seconds and HTTP dates, tolerating malformed values
  with bounded exponential backoff. Non-finite values do not become sleep times.
- Retains server cooldowns across calls on the same client.
- Allows at most three network attempts per call, with 1- and 2-second backoff
  when the server does not specify a longer delay.
- Fails promptly for server delays over 20 seconds and suppresses new requests
  during the remaining cooldown. Semantic Scholar discovery has a 15-second total budget.

A minimal live search (`GRPO`, Semantic Scholar only, limit 1) made three attempts.
All returned HTTP 429 without `Retry-After`. It ended with the existing
`502 INTEGRATION_ERROR` mapping. No rate-limit bypass or further live retry was
attempted. A successful live Semantic Scholar result is not claimed.

Combined searches return available, year-filtered arXiv results when Semantic
Scholar fails. Each result carries `metadata.search_warnings` describing the
unavailable source. This works in either requested-source order. A Semantic
Scholar-only failure, combined search without usable arXiv results, or an arXiv
upstream failure retains the existing integration error behavior and envelope.
No abstract model, response field or router was changed.

Mocked tests cover metadata parsing, identifier lookup, optional credentials,
missing PDFs, numeric/date Retry-After values, retained cooldowns, finite retry
counts, source timeout cancellation, fallback and the API's 502 error envelope.

## Chunking and Developer 3 compatibility

Defaults remain **800 Unicode lexical tokens with 100-token overlap**, counted
with `unicode_lexical_v1`. They are not the embedding model's token counts.
No chunker implementation change was necessary.

Tests confirm zero-based sequential indices, nonempty chunks, section/page
metadata, exact offsets and token counts, overlap within sections and zero overlap
at section boundaries. Additional tests exercise long paragraphs, cross-page
chunks, formulas, symbols, headings, near-maximum overlap and zero overlap. Every
lexical token in those cleaned-text fixtures is covered by a returned chunk.

This coverage concerns cleaned text. PDF reading order, equations, figures and
tables still depend on PyMuPDF; OCR is absent, and heading/noise detection is
heuristic. See [RAG_HANDOFF.md](RAG_HANDOFF.md) for metadata details and recommended
integration tests once the embedding model is available.

## Final automated checks

Executed from `backend/` with the existing virtual environment active and
`TEST_DATABASE_URL` unset in that shell to protect existing PostgreSQL data:

```text
python -m pytest -q       162 passed, 4 skipped, 5 warnings
ruff check .             All checks passed
ruff format --check .    87 files already formatted
```

All 67 original backend tests remain passing. The four skips are explicitly
opt-in live tests. The five warnings are local Python 3.14/PyMuPDF SWIG deprecation
warnings. The PostgreSQL smoke script passed separately under container Python
3.12 and is not included in the pytest count.

## Files changed in this hardening pass

Modified:

- `app/modules/pipeline/common.py`: robust Retry-After parsing and cross-call cooldowns.
- `app/modules/pipeline/service.py`: bounded S2 discovery, arXiv fallback and metadata warnings.
- `tests/modules/test_pipeline_api.py`: combined-search success and S2-only 502 regression.
- `app/modules/pipeline/README.md`: updated failure behavior and safe verification instructions.

Created:

- `tests/modules/test_pipeline_hardening.py`: retry, timeout, source fallback and text-coverage checks.
- `tests/modules/postgres_smoke.py`: standalone live PostgreSQL verification with rollback.
- `app/modules/pipeline/RAG_HANDOFF.md`: short Developer 3 handoff.
- `app/modules/pipeline/HARDENING_REPORT.md`: this evidence and assessment.

Paths above are relative to `backend/`. No dependencies were added or changed.
No contracts, authentication, RAG, LangGraph, schemas or migrations were modified.
No GitHub access, commits, pushes, branch changes or pull requests were performed.

## Remaining limits

- Semantic Scholar live search remains rate limited without a configured key.
- Quota pacing is per provider instance; multiple workers need shared coordination.
- PDF OCR, complex layout fidelity and additional publisher host coverage remain limited.
- Dev 3 must tune actual embedding-token limits and verify real vector indexing/retrieval.
- Rebuild/restart the backend to load local hardening changes into the running API image;
  this verification did not redeploy the existing service or rerun migrations.

## Pull request branch verification

The completed implementation was transferred into `feat/research-data-pipeline`
from remote main `89576be977a9676f5ecf5dfdb6e55e53dc5d5ec1`. The backend architecture,
contracts, routers, migrations and existing tests match that main and were preserved.

Checks were rerun from the separate feature-branch checkout:

- `python -m pytest -q`: 162 passed, four explicitly opt-in live tests skipped,
  five local PyMuPDF SWIG deprecation warnings.
- `ruff check .`: passed.
- `ruff format --check .`: passed (88 files already formatted).
- `git diff --cached --check`: passed.

The PostgreSQL and external-API evidence above records the earlier local hardening
run; live integration tests were not rerun during pull request preparation. Only
pipeline source, tests, documentation, dependency declarations and `.env.example`
are included. Local `.env`, virtual environments, databases, PDFs, caches and
verification artifacts are excluded.
