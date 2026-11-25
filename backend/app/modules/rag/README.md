# Developer 3: RAG (retrieval) module

`PgVectorRetrievalService` implements the existing `RetrievalService` contract
(`app/integrations/retrieval/base.py`). No router, schema or orchestration code changed:
the backend already stores chunks, calls `index_chunks()` during ingestion and exposes
`retrieve()` through `POST /api/v1/retrieval/search` and the agent toolkit.

| Piece | Choice |
|---|---|
| Embeddings | `BAAI/bge-m3`, 1024 dims, normalised, local (sentence-transformers, CPU torch) |
| Vector index | pgvector HNSW, cosine (`m=16`, `ef_construction=128`), iterative scans for filters |
| Lexical | Postgres full-text search, `to_tsvector('english', content)` GIN expression index |
| Fusion | Reciprocal Rank Fusion (`k=60`) |
| Reranker | Cross-encoder `BAAI/bge-reranker-v2-m3`, `max_length=1024`, sigmoid score |
| Citations | `ref` 1..n in rank order, verbatim best-matching snippet, helpers for the agent |

## Enable

```bash
# repo-root .env
RETRIEVAL_PROVIDER=app.modules.rag.service:PgVectorRetrievalService
```

Then `alembic upgrade head` (Docker does this on start) to apply migration `0002`, which
fixes `paper_chunks.embedding` to `vector(1024)` and adds the HNSW and FTS indexes. Vectors
with another dimension are cleared by the migration; rebuild them with the reindex tool.

`GET /ready` shows `retrieval: name=pgvector, is_mock=false`. The provider requires
PostgreSQL; on SQLite every call fails with `502 INTEGRATION_ERROR`.

Models are downloaded from Hugging Face on first use (≈2.3 GB each) and cached in
`~/.cache/huggingface` (or `RAG_CACHE_DIR`). With `RAG_PRELOAD=true` (default) loading starts
in a background thread at startup, so the API comes up immediately; calls made before loading
finishes wait for it and may hit `INTEGRATION_TIMEOUT_SECONDS`. Both models need ≈4–5 GB RAM.

## Settings (`RAG_*`, optional)

| Variable | Default | Meaning |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-m3` | Must produce 1024-dim vectors (DB column) |
| `RAG_EMBEDDING_MAX_SEQ_LENGTH` | `2048` | Longer inputs are truncated (logged) |
| `RAG_EMBED_BATCH_SIZE` | `8` | |
| `RAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Empty or `none` disables reranking |
| `RAG_RERANKER_MAX_LENGTH` | `1024` | Query + passage tokens |
| `RAG_DEVICE` | `cpu` | e.g. `cuda` |
| `RAG_CACHE_DIR` | — | Hugging Face cache folder |
| `RAG_PRELOAD` | `true` | Load models in the background at startup |
| `RAG_VECTOR_CANDIDATES` / `RAG_LEXICAL_CANDIDATES` | `50` / `50` | Candidates per retriever |
| `RAG_RERANK_CANDIDATES` | `20` | Pairs scored per query: `max(this, top_k)` |
| `RAG_RERANK_BATCH_SIZE` | `1` | On CPU with ~1k-token chunks, 1 beats padded batches |
| `RAG_RERANK_TIME_BUDGET_SECONDS` | `60` | Past this, return the RRF order (`rerank_skipped="time_budget"`) instead of timing out; keep ≥15 s below `INTEGRATION_TIMEOUT_SECONDS` (75) |
| `RAG_RRF_K` | `60` | |
| `RAG_HNSW_EF_SEARCH` | `200` | |
| `RAG_DEFAULT_MAX_PER_PAPER` | `3` | Diversity cap |
| `RAG_MIN_CHUNK_CHARS` | `40` | Heading-only chunks are never returned |
| `RAG_MAX_CONCURRENT_INFERENCE` | `1` | Parallel model calls |

## Search request

`POST /api/v1/retrieval/search` (contract §4.4). `filters` is interpreted by this module:

| Key | Type | Meaning |
|---|---|---|
| `mode` | `hybrid` \| `vector` \| `lexical` | Default `hybrid` |
| `rerank` | bool | Default: on when a reranker is configured |
| `year_from`, `year_to` | int | Publication year (date, or Semantic Scholar's `metadata.year`) |
| `sources` | list | `arxiv`, `semantic_scholar`, `manual`, `mock` |
| `categories` | list | arXiv categories, any match (`cs.LG`) |
| `sections` | list | Case-insensitive substring of the chunk's section heading |
| `max_per_paper` | int 1–50 | Default 3; not applied when `paper_ids` names exactly one paper |

Unknown keys or wrong types → `400 INVALID_FILTERS`. Only chunks of papers with
`processing_status=ready` are searched; vectors from another embedding model are ignored.

```json
{"query": "How does GRPO estimate the baseline?", "top_k": 5,
 "filters": {"year_from": 2023, "categories": ["cs.LG"]}}
```

### Scores

- Reranked (default): cross-encoder probability in [0, 1].
- Not reranked: `vector` → cosine similarity; `lexical` → `ts_rank_cd` normalised to [0, 1);
  `hybrid` → RRF score divided by its maximum.

Every item carries `metadata.retrieval` with `vector_rank`, `vector_similarity`,
`lexical_rank`, `lexical_rank_score`, `rrf_score`, `rerank_score`, `reranked`,
`rerank_skipped`, `mode` and the model names, next to the pipeline's `section`, `page_start`,
`page_end`, ... metadata.

### Latency (CPU, 20 cores, Docker)

Embedding a query and both candidate searches take ≈0.1 s. The cross-encoder scores ≈1–2.3 s
per pair for ~1k-token chunks (it varies run to run), so a reranked query takes ≈20–46 s.
Reranking checks a 60 s budget between pairs and falls back to the RRF order (scores then are
normalised RRF) so requests stay inside the backend's 75 s `INTEGRATION_TIMEOUT_SECONDS`. With
the earlier 40 s budget, slow runs fell back to RRF; 60 s gives headroom. The research agent's
whole run is bounded by `AGENT_TIMEOUT_SECONDS` (120 s): budget for one retrieval call per
answer. Use `"rerank": false` for interactive
latency, a GPU (`RAG_DEVICE=cuda`), or a larger timeout for bigger pools. Indexing a 60-chunk
paper takes ≈1–2 min on CPU (within `INGEST_TIMEOUT_SECONDS=300`).

## Citations (for Developer 4)

`citation.ref` equals the rank (1..n). `citation.snippet` is a verbatim substring of the chunk
(the sentence window covering most query terms, ≤ 280 chars). `app.modules.rag.citations`:

- `format_context(chunks)` → numbered evidence block for the prompt, e.g.
  `[1] DeepSeekMath (2024) — § 4.1 GRPO, p. 13` followed by the chunk text.
- `finalize_citations(answer, citations)` → keeps only cited sources, renumbers them 1..n in
  order of first use, rewrites `[n]` markers and removes markers without a source
  (`unknown_refs`), so the UI never shows a dangling citation.

## Tools

```bash
cd backend
python -m app.modules.rag.reindex [--all] [--paper-id UUID] [--dry-run]
python -m app.modules.rag.eval [--golden FILE] [--configs vector,lexical,hybrid,hybrid+rerank] [--details]
```

`reindex` embeds chunks of ready papers that have no vector from the current model
(after migration 0002, a model change, or ingestion with the mock provider).
`eval` reports Recall@1/@5, MRR@10 and latency per configuration on
[`eval_golden.json`](eval_golden.json) (DeepSeekMath, arXiv 2402.03300 must be ingested).

Baseline (2026-11-25, Docker CPU; library of 3 papers / 140 chunks: 2402.03300, 1707.06347,
2305.18290; 12 paraphrased questions; run with `RAG_RERANK_TIME_BUDGET_SECONDS=600`):

| config | R@1 | R@5 | MRR@10 | latency |
|---|---:|---:|---:|---:|
| vector | 0.75 | 0.83 | 0.801 | 0.7 s |
| lexical | 0.17 | 0.92 | 0.437 | 0.1 s |
| hybrid | 0.58 | 1.00 | 0.753 | 0.1 s |
| **hybrid+rerank** | **0.83** | **1.00** | **0.917** | 29 s |

Hybrid fusion finds every answer in the top 5 (lexical recall fills vector misses), and the
cross-encoder puts it first for 10/12 questions. The set is small; grow it with more papers
before tuning `RAG_RRF_K` or candidate sizes.

## Tests

```bash
cd backend
python -m pytest -q tests/modules/test_rag_unit.py tests/modules/test_rag_service.py   # no DB, no models
TEST_DATABASE_URL=postgresql+psycopg://research:research@localhost:5432/research_copilot_test \
  python -m pytest -q tests/modules/test_rag_postgres.py   # real SQL, deterministic fake models
RUN_RAG_LIVE=1 python -m pytest -q tests/modules/test_rag_live.py   # downloads the real models
```

The PostgreSQL tests recreate the schema of the target database: never point them at real data.

## Requests to other owners

| Owner | Request | Why |
|---|---|---|
| Dev 1 | `tests/test_db.py::test_embedding_column_accepts_vectors` writes a 3-dim vector; use 1024 dims | Fails on PostgreSQL after migration 0002 (SQLite unaffected) |
| Dev 1 | Declare the two indexes on `PaperChunk.__table_args__` (snippet below) | `alembic check` otherwise reports them as removable |
| Dev 1 | Add a `hf_cache` volume mounted at `/home/appuser/.cache/huggingface` in compose | Avoids re-downloading ≈4.5 GB when the container is recreated |
| Dev 1 | Optional `section`, `page_start`, `page_end` on `Citation` | Page-accurate citations in the UI (today in `RetrievedChunk.metadata`) |
| Dev 1 | Add the `RAG_*` variables above to `.env.example` | Discoverability |

```python
# app/models/paper.py — PaperChunk
__table_args__ = (
    UniqueConstraint("paper_id", "chunk_index"),
    Index(
        "ix_paper_chunks_embedding_hnsw",
        "embedding",
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 128},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    ),
    Index(
        "ix_paper_chunks_content_fts",
        text("to_tsvector('english', content)"),
        postgresql_using="gin",
    ).ddl_if(dialect="postgresql"),
)
```
