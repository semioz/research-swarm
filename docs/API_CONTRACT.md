# AI Research Copilot — API Contract (v1)

> Owner: Backend (Developer 1). Status: **v1 draft, implemented and tested with mock integrations.**
> The live, always-current schema is Swagger at `http://localhost:8000/docs`
> (raw: `/openapi.json`, snapshot: [`docs/openapi.json`](openapi.json)).
> If this document and Swagger disagree, Swagger wins — and please tell the backend owner.

Contents

1. [Conventions](#1-conventions)
2. [Module ownership](#2-module-ownership)
3. [Errors](#3-errors)
4. [Endpoints](#4-endpoints) — health, auth, papers, retrieval, research, jobs, experiments
5. [Shared objects](#5-shared-objects)
6. [Integration interfaces (Python)](#6-integration-interfaces-python)
7. [Frontend integration flows](#7-frontend-integration-flows)
8. [Assumptions needing confirmation](#8-assumptions-needing-confirmation)
9. [Change policy](#9-change-policy)

---

## 1. Conventions

| Topic | Rule |
|---|---|
| Base URL | `http://localhost:8000` (Docker Compose default) |
| Versioning | All business endpoints live under `/api/v1`. Breaking changes → `/api/v2`. `/health`, `/ready`, `/docs` are unversioned. |
| Format | JSON in, JSON out (`Content-Type: application/json`). UTF-8. |
| Auth | `Authorization: Bearer <access_token>` on every `/api/v1/**` endpoint **except** `POST /auth/register` and `POST /auth/login`. |
| IDs | Backend resources use UUID v4 strings. W&B runs/projects use W&B's own string IDs. |
| Timestamps | ISO-8601 with timezone, UTC (`2026-11-17T15:43:39.485398Z`). Dates: `YYYY-MM-DD`. |
| Pagination | Query `page` (≥1, default 1), `page_size` (1–100, default 20). Response: `{"items": [...], "total": n, "page": p, "page_size": s}`. |
| Nulls | Optional fields are always present in responses and set to `null` when empty (not omitted). |
| Request IDs | Every response has an `X-Request-ID` header (you may send your own). It is also in every error body. Quote it when reporting bugs. |
| Mock data | Any response produced by a teammate module includes a `provider` object. **If `provider.is_mock` is `true`, the content is placeholder data and must be shown as such in the UI** (e.g. a "MOCK" badge). Mock titles start with `[MOCK]`. |
| CORS | Allowed origins come from `CORS_ORIGINS` (default `http://localhost:3000`). |

`provider` object (`ProviderInfo`):

```json
{ "integration": "agent", "name": "mock", "is_mock": true, "available": true }
```

`integration` ∈ `paper_pipeline | retrieval | agent | experiments`.

---

## 2. Module ownership

| Area | Owner | Backend provides | Teammate implements |
|---|---|---|---|
| REST API, auth, DB, migrations, Docker, jobs | Dev 1 Backend | everything in `backend/app/{api,core,db,models,repositories,services}` | — |
| Paper discovery + PDF parsing + chunking | Dev 2 Data | `PaperPipelineService` interface, persistence of papers/chunks, ingest jobs | `search()`, `fetch_and_process()` |
| Embeddings, vector search, reranking, citations | Dev 3 RAG | `RetrievalService` interface, `paper_chunks.embedding` (pgvector) column | `index_chunks()`, `retrieve()`, embedding-dimension migration |
| LangGraph agent | Dev 4 Agent | `ResearchAgentService` interface, sessions/messages persistence, `AgentToolkit` | `run()` |
| W&B experiment analysis | Dev 5 ML | `ExperimentService` interface, `/experiments/*` endpoints | `list_projects()`, `list_runs()`, `get_run()`, `compare_runs()` |
| Next.js UI | Dev 6 Frontend | this contract + Swagger | UI |

How to plug an implementation in: [`docs/INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md).

---

## 3. Errors

Every non-2xx response has exactly this shape:

```json
{
  "error": {
    "code": "NOT_FOUND",
    "message": "Paper not found",
    "details": null,
    "request_id": "9f1c2d3e4b5a69788796a5b4c3d2e1f0"
  }
}
```

- `code` — stable, machine-readable. **Switch on `code`, not on `message`.**
- `message` — human-readable, safe to show.
- `details` — `null`, an object, or (for `VALIDATION_ERROR`) a list of `{ "loc": [...], "msg": "...", "type": "..." }`. User input is never echoed back.

| HTTP | `code` | When |
|---|---|---|
| 400 | `BAD_REQUEST` | Semantically invalid request (e.g. `year_from > year_to`) |
| 401 | `UNAUTHORIZED` | Missing bearer token |
| 401 | `INVALID_TOKEN` | Malformed/forged token, or user no longer exists |
| 401 | `TOKEN_EXPIRED` | Token expired → send user to login |
| 401 | `INVALID_CREDENTIALS` | Wrong email/password on login |
| 401 | `ACCOUNT_DISABLED` | User is deactivated |
| 404 | `NOT_FOUND` | Resource missing **or owned by another user** (we never reveal which) |
| 405 | `METHOD_NOT_ALLOWED` | Wrong HTTP method |
| 409 | `EMAIL_ALREADY_REGISTERED` | Register with existing email |
| 409 | `CONNECTION_EXISTS` | Duplicate W&B project connection |
| 409 | `PAPER_CONFLICT` | Concurrent ingest of the same new paper; retry |
| 422 | `VALIDATION_ERROR` | Body/query/path failed validation |
| 500 | `INTERNAL_ERROR` | Bug. Report the `request_id`. |
| 502 | `INTEGRATION_ERROR` | A teammate module failed (arXiv down, LLM error, ...) |
| 503 | `INTEGRATION_UNAVAILABLE` | The module is `disabled` on this server. `details.integration` names it |
| 504 | `INTEGRATION_TIMEOUT` | The module did not answer within the configured timeout |

For `POST /research/query` failures (502/503/504 after the job was created), `details` also contains `job_id` and `session_id`, so the UI can still open the session.

---

## 4. Endpoints

Summary:

| Method | Path | Auth | Status |
|---|---|---|---|
| GET | `/health` | – | ✅ |
| GET | `/ready` | – | ✅ |
| POST | `/api/v1/auth/register` | – | ✅ |
| POST | `/api/v1/auth/login` | – | ✅ |
| GET | `/api/v1/auth/me` | ✔ | ✅ |
| GET | `/api/v1/papers` | ✔ | ✅ |
| GET | `/api/v1/papers/{paper_id}` | ✔ | ✅ |
| GET | `/api/v1/papers/{paper_id}/chunks` | ✔ | ✅ |
| POST | `/api/v1/papers/search` | ✔ | ✅ (mock pipeline) |
| POST | `/api/v1/papers/ingest` | ✔ | ✅ (mock pipeline) |
| POST | `/api/v1/retrieval/search` | ✔ | ✅ (mock retrieval) |
| POST | `/api/v1/research/sessions` | ✔ | ✅ |
| GET | `/api/v1/research/sessions` | ✔ | ✅ |
| GET | `/api/v1/research/sessions/{session_id}` | ✔ | ✅ |
| DELETE | `/api/v1/research/sessions/{session_id}` | ✔ | ✅ |
| POST | `/api/v1/research/query` | ✔ | ✅ (mock agent) |
| GET | `/api/v1/jobs` | ✔ | ✅ |
| GET | `/api/v1/jobs/{job_id}` | ✔ | ✅ |
| GET | `/api/v1/experiments/projects` | ✔ | ✅ (mock W&B) |
| GET | `/api/v1/experiments/runs` | ✔ | ✅ (mock W&B) |
| GET | `/api/v1/experiments/runs/{run_id}` | ✔ | ✅ (mock W&B) |
| POST | `/api/v1/experiments/compare` | ✔ | ✅ (mock W&B) |
| GET/POST | `/api/v1/experiments/connections` | ✔ | ✅ |
| DELETE | `/api/v1/experiments/connections/{connection_id}` | ✔ | ✅ |

### 4.1 Health

#### `GET /health` — liveness (no I/O)

`200`
```json
{
  "status": "ok",
  "service": "AI Research Copilot API",
  "version": "0.1.0",
  "environment": "development",
  "timestamp": "2026-11-17T15:43:38.952181Z"
}
```

#### `GET /ready` — readiness

Checks DB connectivity, the `vector` extension and that the DB is at the Alembic head revision.
Returns `200` when ready, `503` otherwise (same body). Disabled integrations do **not** make the API unready.

```json
{
  "status": "ready",
  "checks": {
    "database":   { "status": "ok", "detail": "postgresql" },
    "pgvector":   { "status": "ok", "detail": "vector 0.8.0" },
    "migrations": { "status": "ok", "detail": "0001" }
  },
  "integrations": [
    { "integration": "paper_pipeline", "name": "mock", "is_mock": true, "available": true },
    { "integration": "retrieval",      "name": "mock", "is_mock": true, "available": true },
    { "integration": "agent",          "name": "mock", "is_mock": true, "available": true },
    { "integration": "experiments",    "name": "mock", "is_mock": true, "available": true }
  ],
  "timestamp": "2026-11-17T15:43:39.332097Z"
}
```
`checks.*.status` ∈ `ok | error | skipped`.

### 4.2 Auth

Tokens are JWT (HS256), lifetime `ACCESS_TOKEN_EXPIRE_MINUTES` (default 1440 = 24 h). No refresh token in v1: on `TOKEN_EXPIRED`, log in again. Passwords are hashed with Argon2id.

#### `POST /api/v1/auth/register` → `201`

| Field | Type | Rules |
|---|---|---|
| `email` | string | valid email; stored lower-case; unique |
| `password` | string | 8–128 chars |
| `full_name` | string \| null | ≤ 200 chars, optional |

```json
{ "email": "ada@example.com", "password": "correct-horse-battery", "full_name": "Ada Lovelace" }
```

Response (`AuthResponse`) — same as login, so the user is logged in right away:
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "expires_in": 86400,
  "user": {
    "id": "f73d1994-00cd-4297-8326-49994dca15f5",
    "email": "ada@example.com",
    "full_name": "Ada Lovelace",
    "is_active": true,
    "created_at": "2026-11-17T15:43:39.485398Z"
  }
}
```
Errors: `409 EMAIL_ALREADY_REGISTERED`, `422 VALIDATION_ERROR`.

#### `POST /api/v1/auth/login` → `200`

```json
{ "email": "ada@example.com", "password": "correct-horse-battery" }
```
Response: `AuthResponse` (above). Errors: `401 INVALID_CREDENTIALS`, `401 ACCOUNT_DISABLED`, `422`.

#### `GET /api/v1/auth/me` → `200`

Response: `User` (see §5). Errors: `401 UNAUTHORIZED | INVALID_TOKEN | TOKEN_EXPIRED`.

### 4.3 Papers

The paper library is **shared by all users** (papers are not per-user).

#### `GET /api/v1/papers` → `200 Page<Paper>`

Query: `page`, `page_size`, `q` (≤200 chars, case-insensitive substring of title/abstract), `status` (`pending|processing|ready|failed`). Sorted newest first.

```json
{
  "items": [
    {
      "id": "8e6c44cd-bc80-403d-8ddb-da152d55e9d2",
      "arxiv_id": "2402.03300",
      "doi": null,
      "semantic_scholar_id": null,
      "title": "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
      "abstract": "...",
      "authors": ["Zhihong Shao", "Peiyi Wang"],
      "publication_date": "2024-02-05",
      "source_url": "https://arxiv.org/abs/2402.03300",
      "pdf_url": "https://arxiv.org/pdf/2402.03300",
      "source": "arxiv",
      "processing_status": "ready",
      "processing_error": null,
      "metadata": { "categories": ["cs.CL"], "citation_count": 512 },
      "created_at": "2026-11-17T15:43:39.602980Z",
      "updated_at": "2026-11-17T15:43:40.101200Z"
    }
  ],
  "total": 1, "page": 1, "page_size": 20
}
```

#### `GET /api/v1/papers/{paper_id}` → `200 PaperDetail`

`Paper` plus `chunk_count` and `embedded_chunk_count` (how many chunks have a vector). Errors: `404`, `422` (bad UUID).

#### `GET /api/v1/papers/{paper_id}/chunks` → `200 Page<Chunk>`

Chunks ordered by `chunk_index`. Embedding vectors are **not** returned (only `has_embedding`).
```json
{
  "items": [
    {
      "id": "0b0f...", "paper_id": "8e6c...", "chunk_index": 0,
      "content": "We introduce GRPO, a variant of PPO that ...",
      "metadata": { "section": "Introduction", "page": 1 },
      "embedding_model": "BAAI/bge-m3",
      "has_embedding": true
    }
  ],
  "total": 42, "page": 1, "page_size": 20
}
```

#### `POST /api/v1/papers/search` → `200` — external discovery (nothing is stored)

| Field | Type | Rules |
|---|---|---|
| `query` | string | 2–500 chars |
| `sources` | array | subset of `["arxiv", "semantic_scholar"]`, default both |
| `limit` | int | 1–50, default 10 |
| `year_from`, `year_to` | int \| null | 1900–2100, `year_from ≤ year_to` |

```json
{ "query": "recent advances in GRPO", "sources": ["arxiv"], "limit": 5, "year_from": 2024 }
```
Response:
```json
{
  "query": "recent advances in GRPO",
  "items": [
    {
      "title": "DeepSeekMath: ...",
      "abstract": "...",
      "authors": ["Zhihong Shao"],
      "publication_date": "2024-02-05",
      "arxiv_id": "2402.03300",
      "doi": null,
      "semantic_scholar_id": null,
      "source_url": "https://arxiv.org/abs/2402.03300",
      "pdf_url": "https://arxiv.org/pdf/2402.03300",
      "source": "arxiv",
      "citation_count": 512,
      "score": 0.93,
      "metadata": {},
      "paper_id": "8e6c44cd-bc80-403d-8ddb-da152d55e9d2",
      "processing_status": "ready"
    }
  ],
  "total": 1,
  "provider": { "integration": "paper_pipeline", "name": "arxiv-s2", "is_mock": false, "available": true }
}
```
`paper_id` / `processing_status` are set when the paper is already in the library (UI: "Already ingested").
Errors: `400 BAD_REQUEST`, `422`, `502/503/504`.

#### `POST /api/v1/papers/ingest` → `202` — queue download + parse + chunk + index

| Field | Type | Rules |
|---|---|---|
| `papers` | `PaperReference[]` | 1–20 items; each needs ≥1 of `arxiv_id`, `doi`, `semantic_scholar_id` |
| `force` | bool | default `false`; `true` re-processes papers that are already `ready` |

```json
{ "papers": [ { "arxiv_id": "2402.03300" }, { "doi": "10.48550/arXiv.1707.06347" } ], "force": false }
```
Response:
```json
{
  "job": {
    "id": "ad5dfce4-0be7-4068-816b-d54b6248b8c5",
    "job_type": "paper_ingest",
    "status": "queued",
    "session_id": null,
    "result": null,
    "error": null,
    "created_at": "2026-11-17T15:43:39.602980Z",
    "updated_at": "2026-11-17T15:43:39.602980Z",
    "started_at": null,
    "finished_at": null
  },
  "items": [
    { "reference": { "arxiv_id": "2402.03300", "doi": null, "semantic_scholar_id": null },
      "paper_id": "8e6c44cd-bc80-403d-8ddb-da152d55e9d2", "action": "queued", "reason": null },
    { "reference": { "arxiv_id": null, "doi": "10.48550/arXiv.1707.06347", "semantic_scholar_id": null },
      "paper_id": "5a1e...", "action": "skipped", "reason": "already_ingested" }
  ],
  "provider": { "integration": "paper_pipeline", "name": "mock", "is_mock": true, "available": true }
}
```
`reason` ∈ `already_ingested | in_progress | duplicate_in_request` (or `null` when queued).
Failed papers are re-queued automatically on the next ingest request (no `force` needed).

Poll `GET /api/v1/jobs/{job.id}` until `status` is `succeeded` or `failed`. The finished job's `result`:
```json
{
  "papers": [
    { "paper_id": "8e6c...", "status": "ready", "chunks": 42, "indexed": 42 },
    { "paper_id": "77aa...", "status": "failed", "error": "fetch failed: arXiv returned 503" }
  ],
  "succeeded": 1,
  "failed": 1
}
```
The job is `failed` only if **every** paper failed; check `result.failed` for partial failures.
Paper lifecycle: `pending → processing → ready | failed` (`processing_error` explains failures).

### 4.4 Retrieval (RAG)

#### `POST /api/v1/retrieval/search` → `200`

| Field | Type | Rules |
|---|---|---|
| `query` | string | 1–4000 chars |
| `top_k` | int | 1–50, default 8 |
| `paper_ids` | UUID[] \| null | restrict to these papers |
| `min_score` | float \| null | drop results below this score |
| `filters` | object | free-form, interpreted by the RAG module (default `{}`) |

```json
{ "query": "How does GRPO estimate the baseline?", "top_k": 5, "paper_ids": ["8e6c44cd-bc80-403d-8ddb-da152d55e9d2"] }
```
Response:
```json
{
  "query": "How does GRPO estimate the baseline?",
  "items": [
    {
      "chunk_id": "0b0f...", "paper_id": "8e6c...", "chunk_index": 7,
      "content": "GRPO foregoes the critic model, instead estimating the baseline from group scores ...",
      "score": 0.82,
      "metadata": { "section": "Method", "page": 4 },
      "citation": { "ref": 1, "source_type": "paper", "title": "DeepSeekMath: ...", "paper_id": "8e6c...",
                    "chunk_id": "0b0f...", "arxiv_id": "2402.03300", "doi": null, "authors": ["Zhihong Shao"],
                    "year": 2024, "url": "https://arxiv.org/abs/2402.03300",
                    "snippet": "GRPO foregoes the critic model ...", "score": 0.82,
                    "experiment_project": null, "experiment_run_id": null }
    }
  ],
  "provider": { "integration": "retrieval", "name": "mock", "is_mock": true, "available": true }
}
```
Errors: `422`, `502/503/504`.

### 4.5 Research sessions & agent queries

Sessions and messages are **private to their owner** (other users get `404`).

#### `POST /api/v1/research/sessions` → `201 Session`
```json
{ "title": "GRPO vs PPO" }
```
`title` optional (≤255); defaults to `"Untitled research"`.
```json
{ "id": "3c0d...", "title": "GRPO vs PPO", "created_at": "...", "updated_at": "..." }
```

#### `GET /api/v1/research/sessions` → `200 Page<Session>`
Sorted by `updated_at` desc (most recently active first).

#### `GET /api/v1/research/sessions/{session_id}` → `200 SessionDetail`
`Session` + `messages: Message[]` (oldest first). Errors: `404`.

#### `DELETE /api/v1/research/sessions/{session_id}` → `204`
Deletes the session and its messages. Errors: `404`.

#### `POST /api/v1/research/query`

| Field | Type | Rules |
|---|---|---|
| `query` | string | 1–4000 chars, not blank |
| `session_id` | UUID \| null | omit/null → a new session is created, titled from the query |
| `mode` | enum | `auto` (default) \| `discovery` \| `paper_analysis` \| `experiment_analysis` \| `recommendation` |
| `paper_ids` | UUID[] | ≤ 50; focus the agent on these library papers |
| `experiment` | object \| null | `{ "project": "entity/project", "run_ids": ["abc123"] }` (`run_ids` ≤ 20) |
| `background` | bool | default `false` (see below) |

```json
{
  "query": "What are the differences between GRPO and PPO?",
  "session_id": null,
  "mode": "paper_analysis",
  "paper_ids": [],
  "experiment": null,
  "background": false
}
```

- `background: false` → waits for the agent (timeout `AGENT_TIMEOUT_SECONDS`, default 120 s) and returns **`200`** with `assistant_message` filled.
- `background: true` → returns **`202`** immediately with `assistant_message: null`; poll `GET /api/v1/jobs/{job.id}`; when `succeeded`, `job.result.assistant_message_id` is set — reload the session.

Response (`ResearchQueryResponse`, both cases):
```json
{
  "session_id": "3c0d6c1e-2c55-4f7e-9d1b-0b3b8d7e1a22",
  "job": { "id": "e1f2...", "job_type": "research_query", "status": "succeeded", "session_id": "3c0d...",
           "result": { "assistant_message_id": "a9b8..." }, "error": null,
           "created_at": "...", "updated_at": "...", "started_at": "...", "finished_at": "..." },
  "user_message": {
    "id": "71c2...", "session_id": "3c0d...", "role": "user",
    "content": "What are the differences between GRPO and PPO?",
    "citations": [],
    "metadata": { "mode": "paper_analysis", "paper_ids": [], "experiment": null },
    "created_at": "..."
  },
  "assistant_message": {
    "id": "a9b8...", "session_id": "3c0d...", "role": "assistant",
    "content": "GRPO removes PPO's value network and instead normalises rewards within a group of samples [1] ...",
    "citations": [ { "ref": 1, "source_type": "paper", "title": "DeepSeekMath: ...", "arxiv_id": "2402.03300", "...": "..." } ],
    "metadata": {
      "provider": { "integration": "agent", "name": "langgraph", "is_mock": false, "available": true },
      "job_id": "e1f2...",
      "steps": [
        { "type": "plan", "name": "plan", "summary": "Compare objectives, baselines, KL handling", "tool": null,
          "input": null, "output_summary": null, "duration_ms": 850 },
        { "type": "tool_call", "name": "retrieve_chunks", "summary": "Retrieved 6 chunks", "tool": "retrieval",
          "input": { "query": "GRPO baseline" }, "output_summary": "DeepSeekMath ...", "duration_ms": 120 }
      ],
      "recommendations": [
        { "title": "Try group size 16", "description": "...", "hypothesis": "...",
          "suggested_experiment": { "group_size": 16 }, "confidence": "medium", "citation_refs": [1] }
      ],
      "agent": { "model": "..." }
    },
    "created_at": "..."
  },
  "provider": { "integration": "agent", "name": "mock", "is_mock": true, "available": true }
}
```
Rendering: `content` is Markdown; `[n]` markers map to `citations[].ref`.
Errors: `404` (session), `422`, `502 INTEGRATION_ERROR`, `503 INTEGRATION_UNAVAILABLE`, `504 INTEGRATION_TIMEOUT` (with `details.job_id`, `details.session_id`; the user message is kept).

### 4.6 Jobs

#### `GET /api/v1/jobs` → `200 Page<Job>` — my jobs, newest first.
#### `GET /api/v1/jobs/{job_id}` → `200 Job` — poll every 1–2 s. Errors: `404`.

`status`: `queued → running → succeeded | failed`. `error` is `"<CODE>: <message>"` when failed.

> Jobs run in-process (FastAPI background tasks). A server restart while a job is running leaves it
> in `running`; re-submit it. (Acceptable for the MVP; see §8.)

### 4.7 Experiments (W&B)

W&B is the source of truth; nothing here is stored except "connections". `project` is always `entity/project`
(pattern `^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$`).

#### `GET /api/v1/experiments/projects?entity=<entity>` → `200`
`entity` optional (defaults to server `WANDB_ENTITY`).
```json
{
  "items": [ { "entity": "my-team", "name": "grpo-math", "path": "my-team/grpo-math",
               "description": null, "url": "https://wandb.ai/my-team/grpo-math",
               "run_count": 24, "updated_at": "2026-11-10T09:00:00Z" } ],
  "provider": { "integration": "experiments", "name": "mock", "is_mock": true, "available": true }
}
```

#### `GET /api/v1/experiments/runs?project=<entity/project>&state=&tags=&limit=` → `200`
`state` optional (`running|finished|crashed|failed|killed`), `tags` repeatable (`&tags=a&tags=b`, all must match), `limit` 1–200 (default 50).
```json
{
  "project": "my-team/grpo-math",
  "items": [
    { "id": "mockgrpo1", "project": "my-team/grpo-math", "name": "grpo-g8", "state": "finished",
      "created_at": "2025-01-01T00:00:00Z", "tags": ["grpo"],
      "config": { "algorithm": "grpo", "learning_rate": 1e-05, "group_size": 8 },
      "summary_metrics": { "loss": 0.3199, "reward": 0.6758 },
      "url": "https://wandb.ai/my-team/grpo-math/runs/mockgrpo1" }
  ],
  "provider": { "...": "..." }
}
```

#### `GET /api/v1/experiments/runs/{run_id}?project=<entity/project>&include_history=true&metric_keys=loss&metric_keys=reward` → `200`
```json
{
  "run": { "...RunSummary fields...": "...",
           "history": { "loss": [ { "step": 0, "value": 2.1 }, { "step": 10, "value": 1.5 } ],
                        "reward": [ { "step": 0, "value": 0.0 } ] } },
  "provider": { "...": "..." }
}
```
Errors: `404` (run not found), `422`, `502/503/504`.

#### `POST /api/v1/experiments/compare` → `200`
```json
{ "project": "my-team/grpo-math", "run_ids": ["mockppo1", "mockgrpo1"], "metric_keys": ["loss", "reward"] }
```
`run_ids`: 2–10, unique. `metric_keys` optional (default: metrics shared by all runs).
```json
{
  "comparison": {
    "project": "my-team/grpo-math",
    "runs": [ "...RunSummary..." ],
    "config_diff": { "algorithm": { "mockppo1": "ppo", "mockgrpo1": "grpo" },
                     "learning_rate": { "mockppo1": 0.0003, "mockgrpo1": 1e-05 } },
    "metrics": { "loss": { "mockppo1": { "last": 0.49, "min": 0.49, "max": 2.4, "mean": 1.1 },
                           "mockgrpo1": { "last": 0.32, "min": 0.32, "max": 2.1, "mean": 0.9 } } },
    "summary": "GRPO reaches lower loss ..."
  },
  "provider": { "...": "..." }
}
```
`config_diff` only lists keys whose values differ.

#### Connections (W&B projects a user follows; pointer only, no secrets)

- `GET /api/v1/experiments/connections` → `200 Connection[]`
- `POST /api/v1/experiments/connections` → `201 Connection` — body `{ "provider": "wandb", "entity": "my-team", "project": "grpo-math", "display_name": "GRPO math" }`; errors `409 CONNECTION_EXISTS`, `422`
- `DELETE /api/v1/experiments/connections/{connection_id}` → `204`; errors `404`

```json
{ "id": "1d2e...", "provider": "wandb", "entity": "my-team", "project": "grpo-math",
  "display_name": "GRPO math", "created_at": "...", "path": "my-team/grpo-math" }
```

---

## 5. Shared objects

TypeScript-style summary (exact JSON Schemas are in Swagger / `docs/openapi.json`):

```ts
type UUID = string; type DateTime = string; // ISO-8601 UTC

interface User { id: UUID; email: string; full_name: string | null; is_active: boolean; created_at: DateTime }
interface Page<T> { items: T[]; total: number; page: number; page_size: number }
interface ProviderInfo { integration: "paper_pipeline" | "retrieval" | "agent" | "experiments"; name: string; is_mock: boolean; available: boolean }

type ProcessingStatus = "pending" | "processing" | "ready" | "failed";
interface Paper {
  id: UUID; arxiv_id: string | null; doi: string | null; semantic_scholar_id: string | null;
  title: string; abstract: string | null; authors: string[]; publication_date: string | null;
  source_url: string | null; pdf_url: string | null;
  source: "arxiv" | "semantic_scholar" | "manual" | "mock";
  processing_status: ProcessingStatus; processing_error: string | null;
  metadata: Record<string, unknown>; created_at: DateTime; updated_at: DateTime;
}
interface PaperDetail extends Paper { chunk_count: number; embedded_chunk_count: number }
interface Chunk { id: UUID; paper_id: UUID; chunk_index: number; content: string; metadata: Record<string, unknown>; embedding_model: string | null; has_embedding: boolean }

interface Citation {
  ref: number;                       // matches [ref] in answer text
  source_type: "paper" | "experiment" | "web";
  title: string; paper_id: UUID | null; chunk_id: UUID | null;
  arxiv_id: string | null; doi: string | null; authors: string[]; year: number | null; url: string | null;
  snippet: string | null; score: number | null;
  experiment_project: string | null; experiment_run_id: string | null;
}

interface Session { id: UUID; title: string; created_at: DateTime; updated_at: DateTime }
interface SessionDetail extends Session { messages: Message[] }
interface Message {
  id: UUID; session_id: UUID; role: "user" | "assistant" | "system" | "tool";
  content: string; citations: Citation[]; metadata: Record<string, unknown>; created_at: DateTime;
}
interface Job {
  id: UUID; job_type: "research_query" | "paper_ingest"; status: "queued" | "running" | "succeeded" | "failed";
  session_id: UUID | null; result: Record<string, unknown> | null; error: string | null;
  created_at: DateTime; updated_at: DateTime; started_at: DateTime | null; finished_at: DateTime | null;
}
interface AgentStep { type: "plan" | "tool_call" | "reasoning" | "synthesis"; name: string; summary: string; tool: string | null; input: object | null; output_summary: string | null; duration_ms: number | null }
interface Recommendation { title: string; description: string; hypothesis: string | null; suggested_experiment: object | null; confidence: "low" | "medium" | "high" | null; citation_refs: number[] }
// assistant Message.metadata = { provider: ProviderInfo; job_id: UUID; steps: AgentStep[]; recommendations: Recommendation[]; agent: object }
```

---

## 6. Integration interfaces (Python)

All interfaces live in `backend/app/integrations/<module>/base.py`. Implementations subclass the abstract
class, are constructed as `MyService(context)` where `context: ProviderContext` has `.settings` (all env
config, secrets as `SecretStr`) and `.session_factory` (async SQLAlchemy sessions), and are selected via an
env var. Full how-to: [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md).

| Module | Env var | Abstract class |
|---|---|---|
| Data pipeline | `PAPER_PIPELINE_PROVIDER` | `app.integrations.paper_pipeline.base.PaperPipelineService` |
| RAG | `RETRIEVAL_PROVIDER` | `app.integrations.retrieval.base.RetrievalService` |
| Agent | `AGENT_PROVIDER` | `app.integrations.agent.base.ResearchAgentService` |
| Experiments | `EXPERIMENT_PROVIDER` | `app.integrations.experiments.base.ExperimentService` |

Value: `mock` | `disabled` | `package.module:ClassName`. Empty → `mock` in development/test, `disabled` in production.

### 6.1 `PaperPipelineService` (Dev 2)

```python
async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]
async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper
```
- `PaperSearchQuery`: `query, sources, limit, year_from, year_to`
- `PaperReference`: `arxiv_id | doi | semantic_scholar_id` (≥1 set)
- `DiscoveredPaper`: `title, abstract, authors[], publication_date, arxiv_id, doi, semantic_scholar_id, source_url, pdf_url, source, citation_count, score, metadata{}`
- `ProcessedPaper`: `paper: DiscoveredPaper, chunks: list[ChunkData]`; `ChunkData`: `chunk_index (0..n, unique), content, metadata{section, page, char_start, char_end, token_count...}`
- Must **not** touch the DB. The backend upserts the `papers` row, replaces its chunks, then calls `RetrievalService.index_chunks`.

### 6.2 `RetrievalService` (Dev 3)

```python
async def index_chunks(self, request: IndexRequest) -> IndexResult
async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]
```
- `IndexRequest`: `paper_id, chunks: [ChunkToIndex(chunk_id, chunk_index, content, metadata)]` — rows already committed. Write vectors to `paper_chunks.embedding` + `paper_chunks.embedding_model`.
- `IndexResult`: `paper_id, indexed_count, embedding_model`
- `RetrievalQuery`: `query, top_k, paper_ids?, min_score?, filters{}`
- `RetrievedChunk`: `chunk_id, paper_id, chunk_index, content, score, metadata, citation: Citation` (best first; `citation.ref` = 1..n in rank order).
- `paper_chunks.embedding` is an **un-dimensioned** `vector` until the embedding model is agreed; Dev 3 adds the migration that fixes the dimension + HNSW index.

### 6.3 `ResearchAgentService` (Dev 4)

```python
async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse
```
- `AgentRequest`: `query, mode, user_id, session_id, history: [ConversationTurn(role, content)] (oldest first, excludes current query, ≤ RESEARCH_HISTORY_LIMIT), paper_ids[], experiment: {project, run_ids[]} | None, options{}`
- `AgentToolkit`: `papers: PaperPipelineService`, `retrieval: RetrievalService`, `experiments: ExperimentService` — wrap these as LangGraph tools.
- `AgentResponse`: `answer (Markdown with [n]), citations: Citation[], steps: AgentStep[], recommendations: Recommendation[], metadata{}`.
- Must **not** write `research_*` tables; the backend persists the answer. Timeout: `AGENT_TIMEOUT_SECONDS`.

### 6.4 `ExperimentService` (Dev 5)

```python
async def list_projects(self, entity: str | None = None) -> list[ExperimentProject]
async def list_runs(self, query: RunListQuery) -> list[RunSummary]
async def get_run(self, project: str, run_id: str, *, include_history: bool = True, metric_keys: list[str] | None = None) -> RunDetail
async def compare_runs(self, request: RunComparisonRequest) -> RunComparison
```
- Auth with `self.context.settings.wandb_api_key.get_secret_value()`; never return or log it.
- `get_run` raises `app.core.errors.NotFoundError` for unknown runs. Downsample `history` (e.g. ≤ 500 points/metric).

### 6.5 Error rules for all implementations

| Situation | Raise | API result |
|---|---|---|
| Upstream failure (HTTP 5xx, rate limit, LLM error) | `app.integrations.base.IntegrationError("readable message")` | `502 INTEGRATION_ERROR` with your message |
| Thing does not exist | `app.core.errors.NotFoundError("...")` | `404 NOT_FOUND` |
| Bad input the schema can't catch | `app.core.errors.BadRequestError("...")` | `400 BAD_REQUEST` |
| Any other exception | (don't) | `502 INTEGRATION_ERROR`, generic message, stack trace logged server-side |
| Too slow | — | `504 INTEGRATION_TIMEOUT` (backend enforces timeouts) |

---

## 7. Frontend integration flows

1. **Auth**: `POST /auth/register` or `/auth/login` → store `access_token` (memory/`localStorage`) → send `Authorization: Bearer …`. On any `401` with `TOKEN_EXPIRED`/`INVALID_TOKEN` → go to login.
2. **Chat**: `POST /research/query` with `session_id` (or `null` for a new chat).
   Simple: `background: false`, show a spinner, render `assistant_message`.
   Optionally attach ready library papers with `paper_ids` and an experiment project with selected `run_ids` in `experiment`.
   Long queries: `background: true` → poll `GET /jobs/{id}` every 1–2 s → on `succeeded` reload `GET /research/sessions/{session_id}`; on `failed` show `job.error`.
3. **Citations**: render `content` as Markdown; turn `[n]` into links/popovers using `citations.find(c => c.ref === n)`.
4. **Agent trace**: `assistant_message.metadata.steps` → collapsible "how I got this" panel. `metadata.recommendations` → cards.
5. **Paper search → ingest**: `POST /papers/search` → user selects results → `POST /papers/ingest` with their identifiers → poll the job → `GET /papers`.
6. **W&B dashboard**: `GET /experiments/projects` → `GET /experiments/runs?project=` → `GET /experiments/runs/{id}?project=` for charts (`history`) → `POST /experiments/compare`. Manage saved project references with `GET/POST /experiments/connections` and `DELETE /experiments/connections/{id}`.
7. **Mock badge**: if `provider.is_mock` (or `metadata.provider.is_mock` on messages) show a visible "MOCK DATA" label.
8. **Errors**: show `error.message`; branch on `error.code`; include `error.request_id` in bug reports.

Generate TypeScript types from the snapshot if you like: `npx openapi-typescript docs/openapi.json -o src/api/schema.d.ts`.

---

## 8. Assumptions needing confirmation

| # | Assumption | Confirm with |
|---|---|---|
| A1 | Embedding model + dimension not chosen yet; column is un-dimensioned `vector`. Dev 3 picks the model and adds the migration (dimension + HNSW index). | Dev 3 |
| A2 | Paper library is global/shared across users; sessions, messages, jobs and connections are per-user. | Team |
| A3 | Pipeline returns already-chunked text; chunk size/overlap decided by Dev 2 (and agreed with Dev 3). | Dev 2, Dev 3 |
| A4 | One server-wide W&B API key (`WANDB_API_KEY`) is used; no per-user W&B keys in v1. | Dev 5 |
| A5 | Synchronous agent call with a 120 s timeout is acceptable; long runs use `background: true` + polling. No streaming (SSE) in v1 — can be added as `POST /research/query/stream` if needed. | Dev 4, Dev 6 |
| A6 | Background jobs run in-process (FastAPI background tasks); no Celery/Redis. Jobs interrupted by a restart must be re-submitted. | Team |
| A7 | No refresh tokens; 24 h access token. | Dev 6 |
| A8 | Citation numbering `[n]` ↔ `Citation.ref` is the single convention for answers. | Dev 3, Dev 4, Dev 6 |
| A9 | Agent's `AgentStep.type` values `plan | tool_call | reasoning | synthesis` cover the LangGraph trace. | Dev 4 |
| A10 | Paper `source` values `arxiv | semantic_scholar | manual | mock` (DB check constraint). Adding a value needs a migration. | Dev 2 |

---

## 9. Change policy

- Additive changes (new optional fields, new endpoints) are allowed in v1; clients must ignore unknown fields.
- Renaming/removing fields or changing types is a breaking change → discuss in the team channel first.
- Changes to `app/integrations/*/base.py` contracts require agreement between the backend owner and the module owner.
- Regenerate the OpenAPI snapshot after API changes: `cd backend && python scripts/export_openapi.py`.
