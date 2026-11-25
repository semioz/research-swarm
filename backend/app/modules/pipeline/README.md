# Developer 2: Research Data Pipeline

`ArxivS2PipelineService` implements the existing `PaperPipelineService` contract.
It discovers papers through arXiv and Semantic Scholar, resolves references,
downloads open-access PDFs, extracts text with PyMuPDF and returns `ProcessedPaper`
containing the existing `DiscoveredPaper` and `ChunkData` models.

The provider never opens a database session. Backend orchestration stores paper
metadata and chunks, then passes their database IDs and content to
`RetrievalService.index_chunks()`. A mock retrieval provider leaves embeddings
empty even when pipeline ingestion succeeds.

## Enable and run

From the repository root:

```bash
cd backend
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
export PAPER_PIPELINE_PROVIDER=app.modules.pipeline.service:ArxivS2PipelineService
# Optional, for Semantic Scholar's authenticated quota:
# export SEMANTIC_SCHOLAR_API_KEY=...  # or set it privately in repo-root .env
uvicorn app.main:app --reload
```

Set the provider in your local repo-root `.env` or export it as shown above.
The `.env.example` selects it for new installations. Preserve existing local
configuration; an explicit environment variable overrides it. The backend already provides
`semantic_scholar_api_key` in settings, so no settings contract changes are needed.
No API key is required for arXiv. Do not commit `.env` or API keys.

A running PostgreSQL instance with the existing migrations is required for the
normal backend. Once Docker Desktop is running, the existing stack can be started
from the repository root with `docker compose up --build`. No Compose changes are
needed. See the project's backend setup instructions for manual PostgreSQL setup.

Authenticate through the existing registration/login endpoints, then use the
bearer token in Swagger at `http://localhost:8000/docs`. Search with:

```json
{
  "query": "GRPO reinforcement learning",
  "sources": ["arxiv"],
  "limit": 5,
  "year_from": 2024
}
```

POST this to `/api/v1/papers/search`. Use `sources: ["semantic_scholar"]` or both
source names for other searches. An empty source list returns no results.
Each requested source is called once. If Semantic Scholar fails but filtered
arXiv results are available, those results are returned with a warning under
`metadata.search_warnings`. A Semantic Scholar-only failure, a combined search
with no usable arXiv results, or an arXiv upstream failure still raises
`IntegrationError`. Semantic Scholar discovery has a 15-second total budget.
Results are deduplicated and limited after filtering. For ingestion, POST to
`/api/v1/papers/ingest`:

```json
{"papers": [{"arxiv_id": "2402.03300"}]}
```

DOI and Semantic Scholar IDs also work through the existing `PaperReference`
fields (`doi`, `semantic_scholar_id`). Poll `/api/v1/jobs/{job_id}`, then inspect
`/api/v1/papers/{paper_id}` and `/api/v1/papers/{paper_id}/chunks`. The provider is
reported as `arxiv-s2` with `is_mock: false`; check the retrieval provider separately
before claiming real embeddings or retrieval.

The original dictionary-based discovery entry point remains available:

```bash
python -m app.modules.pipeline.test_manual
```

## Metadata and identifiers

arXiv searches rank by relevance by default and use explicitly scoped AND terms;
double quotes group phrases.
Publication-year bounds are sent upstream and checked against returned metadata.
Semantic Scholar year-only results keep `publication_date=null` and store the
known year in `metadata.year`. Missing abstracts, citation counts, DOIs and PDFs
remain absent; no values or paper content are invented.

arXiv IDs use an unversioned canonical key for deduplication. The exact revision
is retained in `metadata.arxiv_version`, `metadata.arxiv_versioned_id` and the
canonical source/PDF URLs. Explicit version references resolve and download that
revision. Deduplication uses arXiv IDs, case-insensitive normalized DOIs, Semantic
Scholar IDs, and arXiv DOI aliases; equal titles alone are insufficient.

Semantic Scholar metadata enriches arXiv ingestion when available. Its failure
does not prevent processing an available arXiv PDF. API keys are sent only on
Semantic Scholar API requests and are never attached to PDF downloads.

Protocol references: [arXiv API manual](https://info.arxiv.org/help/api/user-manual.html)
and [Semantic Scholar Academic Graph API](https://api.semanticscholar.org/api-docs/graph).
The Semantic Scholar `year` filter uses an inclusive hyphenated range, such as
`2024-2025` or `2024-`.

## Download, extraction and chunk limits

- Metadata responses: 5 MiB maximum; up to three attempts for transient failures,
  exponential backoff and `Retry-After` handling (delay seconds or HTTP dates).
  Server cooldowns persist across calls; delays over 20 seconds fail promptly and
  suppress additional requests during the cooldown. No more than three attempts
  are made in one call. arXiv API requests are serialized
  with a 3.1-second minimum start interval per provider instance; Semantic Scholar
  uses 1.1 seconds. Deploy one provider instance per upstream quota or coordinate
  pacing externally when scaling workers.
- PDF downloads: approved HTTPS scholarly hosts only, no embedded credentials or
  custom ports; every redirect is checked, up to five redirects. The explicit host
  list is `PDF_HOSTS` in `pdf_parser.py`. Unknown publishers and redirects outside
  this list fail safely. Expand the reviewed list when adding a publisher.
- PDF content: streamed in bounded chunks, 30 MiB download limit, 60-second total
  download deadline, content-type and `%PDF-` validation. Missing, forbidden or
  invalid PDFs produce an `IntegrationError`; missing paper records produce a
  `NotFoundError`.
- Extraction: maximum 500 pages and five million extracted characters, page-aware
  text, ligature/whitespace cleanup and repeated margin/header/footer suppression.
  PyMuPDF extraction runs through `asyncio.to_thread()` and is serialized across
  worker threads. PDF CPU work already running in a thread finishes even if its
  caller is cancelled; the backend's ingestion deadline bounds the awaited call.
- Chunks: default size 800 and overlap 100 **Unicode lexical tokens**, using
  `\w+|[^\w\s]`. This is an accurately counted local tokenizer, not an embedding
  model's tokenizer. Dev 3 should tune it for the chosen model. Configure through
  `ChunkConfig(size=..., overlap=...)`, or set the service's `chunk_config` at
  construction. No new environment settings or RAG changes were introduced.
- Section boundaries take priority for substantial sections. Short sections and
  heading-only segments merge with neighbouring content; overlap applies within
  each resulting group. Sentence
  boundaries are preferred near the size limit; oversized sentences are split.
  Metadata includes section, one-based page start/end, zero-based sequential chunk
  index, exact character start/end (end exclusive) into `ParsedPDF.text`, token
  count and tokenizer name. `offset_basis` is `cleaned_pdf_text`, not original PDF
  byte offsets. Chunks never contain only whitespace.

OCR is not implemented: scanned/image-only PDFs fail with a readable error.
Complex equations, tables and multi-column reading order remain subject to
PyMuPDF extraction quality. Section recognition is heuristic. PDFs behind login,
paywalls or unapproved hosts cannot be ingested. The backend's existing timeouts
and error mapping remain authoritative.

## Automated checks

From `backend/` with the virtual environment active:

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

Ordinary tests mock external HTTP and generate small synthetic PDFs. They cover
normalization, source/year filters, identifier deduplication, errors/retries,
download limits and redirects, PDF extraction, chunk overlap/offsets, provider
loading/cleanup and the unchanged search/ingest API with persisted chunks.

Real API tests are separate and explicitly opt-in:

```bash
RUN_PIPELINE_LIVE=1 python -m pytest -q -s tests/modules/test_pipeline_live.py
```

Individual tests can be selected to avoid quota-dependent Semantic Scholar search:

```bash
RUN_PIPELINE_LIVE=1 python -m pytest -q -s \
  tests/modules/test_pipeline_live.py::test_live_arxiv_search \
  tests/modules/test_pipeline_live.py::test_live_pdf_ingestion \
  tests/modules/test_pipeline_live.py::test_live_api_search_and_ingest_with_temporary_sqlite
```

The live API test runs the unchanged FastAPI app through ASGI with a disposable
SQLite database and real upstream requests. It creates only temporary local data
and does not require a running backend server. It is not PostgreSQL verification.
Semantic Scholar live tests can fail when the shared unauthenticated quota is
exhausted; optionally configure a private API key and rerun.

## Initial implementation verification (prior run)

- Automated checks: 140 passed, four opt-in live tests skipped; all 67 existing
  backend tests pass. `ruff check .` and `ruff format --check .` pass. PyMuPDF
  emits five SWIG deprecation warnings on the local Python 3.14 interpreter.

- Live arXiv search returned five papers for the exact GRPO/year-filtered query,
  including `2611.23633` (Option-GRPO) and `2611.23124` (hint-augmented GRPO).
- Live PDF processing of `2402.03300` (DeepSeekMath) extracted 30 pages into 59 chunks.
- The live ASGI API test returned five search results with `provider.is_mock=false`;
  ingestion persisted 59 chunks and completed its job. The mock RAG provider
  produced zero embedded chunks.
- Semantic Scholar live search remained rate limited after retries. Its request
  format, parsing, identifier lookup and failure handling passed mocked tests;
  successful live Semantic Scholar search is not claimed.
- Docker CLI is installed but its daemon socket is absent. Nothing was listening
  on local backend port 8000 or PostgreSQL port 5432, so running-server and
  PostgreSQL verification were unavailable.
- Only local source/configuration/test files and the project virtual environment
  were changed. No GitHub operations, branches, commits or pushes were performed.

## Final hardening and PostgreSQL verification

See [HARDENING_REPORT.md](HARDENING_REPORT.md) for the final checks, current results
and local file changes, and [RAG_HANDOFF.md](RAG_HANDOFF.md) for Developer 3's note.
The earlier verification results describe the initial implementation only.

To verify an already migrated PostgreSQL database without resetting it:

```bash
cd backend
source .venv/bin/activate
python -m tests.modules.postgres_smoke
```

This standalone verifier deliberately does not use `tests/conftest.py` database
fixtures. It inserts fresh verification rows through the existing API inside an
outer transaction, joins backend sessions in rollback-only mode, checks metadata,
chunks, status, duplicate ingestion and pagination, then rolls back and checks
original row counts. It never runs migrations or modifies existing paper rows.
The database URL and real provider must already be configured. Existing project
PostgreSQL test fixtures **drop and recreate the public schema**; do not point
`TEST_DATABASE_URL` at an existing database. For the ordinary regression run, use
`unset TEST_DATABASE_URL` in the test shell so its default temporary SQLite is used.

When the host PostgreSQL connection is unavailable, the verifier can run as a
separate process in the existing API container using the latest local pipeline
files in a temporary directory. This leaves the running server image and project
configuration unchanged. Rebuild/restart your backend when ready to load local
source changes into the running service.

## Initial implementation file changes

Created:

- `backend/app/modules/pipeline/common.py`
- `backend/app/modules/pipeline/semantic_scholar_client.py`
- `backend/app/modules/pipeline/pdf_parser.py`
- `backend/app/modules/pipeline/chunker.py`
- `backend/app/modules/pipeline/README.md`
- `backend/tests/modules/conftest.py`
- `backend/tests/modules/test_pipeline.py`
- `backend/tests/modules/test_pipeline_api.py`
- `backend/tests/modules/test_pipeline_live.py`
- Repo-root `.env` (ignored by Git; only the provider selection was added).

Modified:

- `backend/app/modules/pipeline/arxiv_client.py`
- `backend/app/modules/pipeline/service.py`
- `backend/app/modules/pipeline/test_manual.py`
- `backend/requirements.txt`
- Repo-root `.env.example`

Dependencies added: `pymupdf>=1.24.10,<2.0` and `defusedxml>=0.7.1,<1.0`.
Installed locally in `backend/.venv`: PyMuPDF 1.28.2 and defusedxml 0.7.1.


## Retrieval-quality update (25 November 2026)

Heading detection rejects years, ISBN/ISSN identifiers, author-initial lists and
procedural numbered steps. References/bibliography blocks suppress further
heading detection until an explicit appendix. Familiar scientific titles and
numbered titles with standalone block structure remain eligible. PDF block
separation is now preserved to supply that context. These heuristics affect
section labels only; rejected candidates remain in the paper text.

The defaults remain **800 lexical tokens / 100 overlap**. Small sections (below
80 tokens at the default size) and parent headings without body text join adjacent
content before splitting. Every output window still respects the configured
maximum; short final tails are rebalanced when needed. A wholly short document
stays short. `metadata.section` describes the section contributing the most body
text; additive `metadata.sections` lists all section labels covered by a merged
chunk. Page ranges and exact cleaned-text offsets are recalculated. Overlap resets
between groups and is accurately counted within a group, even when it crosses a
merged section boundary.

Extraction removes unrecoverable replacement-glyph-only noise, repairs a narrow
pattern of doubled mathematical drawing labels before title-like figure text,
and compacts fragmented percentage-heavy rows. It preserves ambiguous benchmark
values, equations, explanatory prose and captions; it does not guess table
headers or discard valid numerical data. Complex table/figure reconstruction and
perfect heading recognition remain outside these heuristics.

**Existing stored text, chunks, indices and offsets may differ after this update.**
Previously indexed papers need an explicitly scheduled reprocessing pass through
the existing ingestion flow and replacement/reindexing of their RAG embeddings.
Do not combine old vectors with new chunks. This change does not itself reprocess
papers, write to a database, or invoke indexing. Coordinate with Developer 3,
whose models are `BAAI/bge-m3` and `bge-reranker-v2-m3`; lexical counts remain
separate from those models' token budgets. No chunk-size increase or RAG code
change is included.

Validation for this update: the pipeline suite passed 124 tests (four opt-in live
tests skipped); the full backend suite passed 191 tests (four skipped), including
all 67 original backend tests. The 29 new quality regressions cover the reported
examples, complete cleaned-text token coverage, bounded merging, metadata,
scientific-content preservation and relevance search with year filters. Ruff
lint and formatting checks passed. Five local PyMuPDF SWIG deprecation warnings
remain. No live paper APIs, databases, production ingestion or reindexing were invoked
by this verification.
