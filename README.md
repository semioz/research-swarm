# research-swarm — AI Research Copilot

An agentic RAG system for scientific research and experiment analysis: paper discovery
(arXiv, Semantic Scholar), RAG over ingested papers, a LangGraph research agent, and
Weights & Biases experiment analysis, behind a FastAPI backend and a Next.js frontend.

| Doc | For |
|---|---|
| [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) | Everyone — REST endpoints, schemas, errors, module interfaces |
| [`docs/INTEGRATION_GUIDE.md`](docs/INTEGRATION_GUIDE.md) | Data / RAG / Agent / W&B developers — how to plug your module in |
| [`docs/openapi.json`](docs/openapi.json) | Frontend — OpenAPI snapshot for type generation |
| `http://localhost:8000/docs` | Live Swagger UI |

## Quick start (Docker)

Requirements: Docker Desktop with Compose v2.24+.

```bash
docker compose up --build
```

- API: http://localhost:8000 — Swagger: http://localhost:8000/docs
- Frontend: http://localhost:3000
- Health: http://localhost:8000/health — Readiness (DB, pgvector, migrations): http://localhost:8000/ready
- PostgreSQL 16 + pgvector on `localhost:5432` (`research` / `research` / `research_copilot`)

Migrations run automatically on API start. No `.env` is needed for the first run; to customise,
`cp .env.example .env` (never commit `.env`).
To stop the services without removing the database volume, run `docker compose down`.

The Next.js frontend is built as a production image and proxies `/api/v1`, `/health`, and `/ready`
to the FastAPI `api` service. To use a different host port for the frontend, set `FRONTEND_PORT`
in `.env` (default: `3000`).

Until teammates' modules are plugged in, the paper pipeline, retrieval, agent and W&B
integrations run as **clearly labelled mocks** (`provider.is_mock: true`, titles prefixed `[MOCK]`).
With `APP_ENV=production`, mocks are refused and unconfigured integrations return
`503 INTEGRATION_UNAVAILABLE`.

## Local development (without Docker)

Requirements: Python 3.11+ and a PostgreSQL 16 with the `vector` extension (or just run
`docker compose up db`).

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
alembic upgrade head             # uses DATABASE_URL from ../.env or the environment
uvicorn app.main:app --reload
```

Windows note: psycopg's async driver needs the selector event loop. `--reload` already uses it;
without `--reload` start with `uvicorn app.main:app --loop asyncio:SelectorEventLoop`.

Run the frontend separately in another terminal:

```bash
cd frontend
npm ci
npm run dev
```

The development server is available at http://localhost:3000 and proxies API requests to
http://localhost:8000.

## Tests

```bash
cd backend
python -m pytest -q                                  # SQLite, no Docker/credentials needed
TEST_DATABASE_URL=postgresql+psycopg://research:research@localhost:5432/research_copilot_test \
  python -m pytest -q                                # same suite on PostgreSQL + real Alembic migrations
ruff check . && ruff format --check .
```

## Repository layout

```
.
├── docker-compose.yml        FastAPI + PostgreSQL/pgvector
├── .env.example              all configuration knobs
├── frontend/                 Next.js research chat, paper search, W&B dashboard
├── docs/                     API contract, integration guide, OpenAPI snapshot
└── backend/
    ├── Dockerfile
    ├── requirements.txt / requirements-dev.txt
    ├── alembic/ + alembic.ini  migrations
    ├── app/
    │   ├── main.py           app factory
    │   ├── api/              routers (/health, /ready, /api/v1/...)
    │   ├── core/             config, security (JWT, Argon2), errors, logging
    │   ├── db/ models/       SQLAlchemy 2.x async models
    │   ├── repositories/     DB access
    │   ├── schemas/          Pydantic v2 request/response models
    │   ├── services/         ingest + research orchestration, background jobs
    │   ├── integrations/     module contracts + mock/disabled adapters
    │   └── modules/          (teammates' implementations)
    ├── scripts/export_openapi.py
    └── tests/
```

## Team

| Dev | Area |
|---|---|
| 1 | Backend & architecture (FastAPI, PostgreSQL/pgvector, auth, Docker, API contracts) |
| 2 | Research data pipeline (arXiv, Semantic Scholar, PDF parsing, chunking) |
| 3 | RAG (embeddings, vector/hybrid search, reranking, citations) |
| 4 | AI agent (LangGraph planning, tool calling, synthesis) |
| 5 | ML / experiments (W&B runs, metrics, comparisons) |
| 6 | Frontend (Next.js research chat, paper search, W&B dashboard) |
