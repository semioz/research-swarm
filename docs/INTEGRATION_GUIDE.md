# Integration Guide — plugging your module into the backend

Audience: Dev 2 (Data Pipeline), Dev 3 (RAG), Dev 4 (Agent), Dev 5 (W&B). Frontend: see
[`API_CONTRACT.md` §7](API_CONTRACT.md#7-frontend-integration-flows).

The backend is a **modular monolith**: your module is a Python package inside `backend/app/modules/`
that implements one abstract class. The API layer never imports your code directly; it is
selected through an environment variable, so you never have to edit routers or endpoints.

```
backend/app/
├── api/            REST routers (backend owner)
├── core/           config, security, errors, logging
├── db/ models/     SQLAlchemy + Alembic
├── repositories/   DB access
├── services/       orchestration (ingest jobs, research queries)
├── integrations/   ← THE CONTRACTS
│   ├── base.py                 ProviderContext, IntegrationError, ...
│   ├── registry.py             loads providers from env vars
│   ├── paper_pipeline/{base,mock}.py
│   ├── retrieval/{base,mock}.py
│   ├── agent/{base,mock}.py
│   └── experiments/{base,mock}.py
└── modules/        ← YOUR CODE GOES HERE (create your package)
    ├── pipeline/   Dev 2
    ├── rag/        Dev 3
    ├── agent/      Dev 4
    └── wandb/      Dev 5
```

## 1. The 5-step recipe

1. Create your package, e.g. `backend/app/modules/rag/__init__.py` and `service.py`.
2. Subclass the abstract class from `app/integrations/<module>/base.py` and implement every
   `@abstractmethod`. Give it a `provider_name`.
3. Add your third-party dependencies to `backend/requirements.txt` (pinned with a range, in a
   commented block with your name).
4. Point the env var at your class (in the repo-root `.env`):
   `RETRIEVAL_PROVIDER=app.modules.rag.service:PgVectorRetrievalService`
5. Restart (`docker compose up --build`) and check `GET /ready` → your integration shows
   `"name": "<provider_name>", "is_mock": false`. Then exercise it through Swagger (`/docs`).

Rules of the road:

- Constructor signature is `__init__(self, context: ProviderContext)`. Call `super().__init__(context)`.
  Heavy setup (loading a model, creating an `httpx.AsyncClient`) goes in `__init__`; close
  clients in `async def aclose(self)`.
- Everything is `async`. Wrap blocking/CPU-bound calls (sentence-transformers, `wandb.Api()`,
  PDF parsing) in `await asyncio.to_thread(...)` so you don't freeze the server.
- Read config/secrets from `self.context.settings` (e.g. `settings.wandb_api_key.get_secret_value()`).
  Need a new setting? Ask the backend owner to add it to `app/core/config.py` + `.env.example`.
- **Never log or return secrets.** Never put API keys in exception messages.
- Raise `IntegrationError("readable message")` for upstream failures, `NotFoundError` for missing
  things (see [API_CONTRACT §6.5](API_CONTRACT.md#65-error-rules-for-all-implementations)).
  Timeouts are enforced by the backend.
- Don't change `base.py` contracts on your own — propose the change to the backend owner, because
  the frontend and other modules depend on them. Adding optional fields is usually fine.
- Keep the mock working: tests run with mocks and must not need your credentials.

## 2. Per-module notes

### Dev 2 — `PaperPipelineService` (`PAPER_PIPELINE_PROVIDER`)

```python
# backend/app/modules/pipeline/service.py
from typing import ClassVar

import httpx

from app.core.errors import NotFoundError
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.paper_pipeline.base import (
    ChunkData, DiscoveredPaper, PaperPipelineService, PaperReference, PaperSearchQuery, ProcessedPaper,
)


class ArxivS2PipelineService(PaperPipelineService):
    provider_name: ClassVar[str] = "arxiv-s2"

    def __init__(self, context: ProviderContext) -> None:
        super().__init__(context)
        self.http = httpx.AsyncClient(timeout=30)

    async def aclose(self) -> None:
        await self.http.aclose()

    async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]:
        ...  # call arXiv / Semantic Scholar, map to DiscoveredPaper(source="arxiv" | "semantic_scholar")

    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        ...  # metadata + PDF download + parse + chunk
        return ProcessedPaper(paper=metadata, chunks=[ChunkData(chunk_index=i, content=text, metadata={"section": s, "page": p}) ...])
```

- You never touch the DB. The backend creates/updates the `papers` row, **replaces** all chunks of
  that paper with yours, then calls the RAG module to index them.
- `chunk_index` must be unique per paper (0..n-1). Put section/page/offsets into `metadata`.
- `DiscoveredPaper.source` must be one of `arxiv | semantic_scholar | manual | mock`.
- Agree chunk size/overlap with Dev 3.

### Dev 3 — `RetrievalService` (`RETRIEVAL_PROVIDER`)

You own `paper_chunks.embedding` (pgvector) and `paper_chunks.embedding_model`. Use
`self.context.session_factory()` for DB access. Verified snippet (PostgreSQL + pgvector):

```python
# backend/app/modules/rag/service.py
import asyncio
from typing import ClassVar

from sqlalchemy import select, update

from app.integrations.retrieval.base import (
    IndexRequest, IndexResult, RetrievalQuery, RetrievalService, RetrievedChunk,
)
from app.models import Paper, PaperChunk
from app.schemas.common import Citation

MODEL = "BAAI/bge-small-en-v1.5"  # example only - pick and agree on yours


class PgVectorRetrievalService(RetrievalService):
    provider_name: ClassVar[str] = "pgvector"

    async def index_chunks(self, request: IndexRequest) -> IndexResult:
        vectors = await asyncio.to_thread(self._embed, [c.content for c in request.chunks])
        async with self.context.session_factory() as db:
            for chunk, vec in zip(request.chunks, vectors, strict=True):
                await db.execute(
                    update(PaperChunk).where(PaperChunk.id == chunk.chunk_id)
                    .values(embedding=vec, embedding_model=MODEL)
                )
            await db.commit()
        return IndexResult(paper_id=request.paper_id, indexed_count=len(vectors), embedding_model=MODEL)

    async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        [qvec] = await asyncio.to_thread(self._embed, [query.query])
        distance = PaperChunk.embedding.cosine_distance(qvec)
        stmt = (
            select(PaperChunk, Paper, distance.label("distance"))
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .where(PaperChunk.embedding.is_not(None))
            .order_by(distance)
            .limit(query.top_k)
        )
        if query.paper_ids:
            stmt = stmt.where(PaperChunk.paper_id.in_(query.paper_ids))
        async with self.context.session_factory() as db:
            rows = (await db.execute(stmt)).all()
        return [
            RetrievedChunk(
                chunk_id=c.id, paper_id=p.id, chunk_index=c.chunk_index, content=c.content,
                score=1 - d, metadata=c.chunk_metadata,
                citation=Citation(ref=i, title=p.title, paper_id=p.id, chunk_id=c.id, arxiv_id=p.arxiv_id,
                                  doi=p.doi, authors=p.authors, url=p.source_url, snippet=c.content[:280],
                                  year=p.publication_date.year if p.publication_date else None, score=1 - d),
            )
            for i, (c, p, d) in enumerate(rows, start=1)
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        ...
```

**Embedding dimension migration (you own this).** The column is created as un-dimensioned `vector`
because the model wasn't chosen yet. Once agreed:

```bash
cd backend
alembic revision -m "fix embedding dimension and add hnsw index"
```
```python
def upgrade() -> None:
    op.execute("UPDATE paper_chunks SET embedding = NULL")          # if old vectors have another dim
    op.execute("ALTER TABLE paper_chunks ALTER COLUMN embedding TYPE vector(384)")
    op.execute("CREATE INDEX ix_paper_chunks_embedding_hnsw ON paper_chunks "
               "USING hnsw (embedding vector_cosine_ops)")

def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_paper_chunks_embedding_hnsw")
    op.execute("ALTER TABLE paper_chunks ALTER COLUMN embedding TYPE vector")
```
Also update `EmbeddingType` in `app/db/base.py` to `Vector(384)` in the same PR so `alembic check`
stays clean. Hybrid search (e.g. a `tsvector` column + GIN index) goes in a migration the same way.

### Dev 4 — `ResearchAgentService` (`AGENT_PROVIDER`)

```python
# backend/app/modules/agent/service.py
from typing import ClassVar

from app.integrations.agent.base import AgentRequest, AgentResponse, AgentToolkit, ResearchAgentService
from app.integrations.retrieval.base import RetrievalQuery


class LangGraphResearchAgent(ResearchAgentService):
    provider_name: ClassVar[str] = "langgraph"

    def __init__(self, context):
        super().__init__(context)
        self.graph = build_graph()              # compile once

    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        # tools.retrieval.retrieve(RetrievalQuery(...)), tools.papers.search(...),
        # tools.experiments.list_runs(...) -> wrap them as LangGraph tools
        state = await self.graph.ainvoke({...})
        return AgentResponse(answer=..., citations=[...], steps=[...], recommendations=[...])
```

- The backend persists the conversation; you receive `request.history` (oldest first) and return
  one `AgentResponse`. Don't write to `research_*` tables.
- Number citations `ref=1..n` and use `[n]` in `answer` (frontend links them).
- `steps` is what the UI shows as the reasoning trace — keep summaries short and human-readable.
- `request.mode` is a hint (`auto` means you decide). `request.paper_ids` / `request.experiment`
  narrow the scope when the user selected papers or a W&B project.
- LLM key: `self.context.settings.llm_api_key` (add more settings via the backend owner).
- Timeout: `AGENT_TIMEOUT_SECONDS` (default 120). For longer runs the frontend uses `background: true`.

### Dev 5 — `ExperimentService` (`EXPERIMENT_PROVIDER`)

- `wandb.Api()` is synchronous → `await asyncio.to_thread(...)`.
- API key: `self.context.settings.wandb_api_key.get_secret_value()`; default entity:
  `self.context.settings.wandb_entity`. Never echo them.
- `get_run` → `NotFoundError` for unknown runs. Downsample `history` (≤ ~500 points per metric).
- `compare_runs` → fill `config_diff` with **only differing** keys, `metrics` with
  last/min/max/mean per run, and a short `summary` sentence.
- Run state strings: `running | finished | crashed | failed | killed` (W&B's own values).

## 3. Testing your module

```bash
cd backend
python -m pytest -q                       # backend suite (uses mocks, no credentials)
```

Run the API with your provider locally (outside Docker):

```bash
# repo-root .env:  RETRIEVAL_PROVIDER=app.modules.rag.service:PgVectorRetrievalService
cd backend
uvicorn app.main:app --reload
```

Write your own unit tests in `backend/tests/modules/test_<yours>.py`. Tests must not call real
external APIs by default; mark live tests and skip them without credentials, e.g.
`@pytest.mark.skipif(not os.getenv("WANDB_API_KEY"), reason="needs W&B")`.

To check the whole API against your implementation, reuse the fixtures in `tests/conftest.py`
with a `settings_overrides` fixture in your test module:

```python
import pytest

@pytest.fixture
def settings_overrides():
    return {"retrieval_provider": "app.modules.rag.service:PgVectorRetrievalService"}
```

## 4. Checklist before you open a PR

- [ ] Implements every abstract method; `provider_name` set; `is_mock` left `False`.
- [ ] No secrets in code, logs, exceptions or responses. `.env` not committed.
- [ ] Blocking calls wrapped in `asyncio.to_thread`.
- [ ] New dependencies added to `backend/requirements.txt`.
- [ ] `python -m pytest -q` and `ruff check .` pass in `backend/`.
- [ ] `GET /ready` shows your provider; Swagger calls work end to end.
- [ ] Any contract change agreed with the backend owner and reflected in `docs/API_CONTRACT.md`.
