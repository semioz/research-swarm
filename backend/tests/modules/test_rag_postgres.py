"""RAG provider against real PostgreSQL + pgvector (real SQL, fake deterministic models).

Runs only when TEST_DATABASE_URL points at PostgreSQL, e.g.
    TEST_DATABASE_URL=postgresql+psycopg://research:research@localhost:5432/research_copilot_test
The shared fixtures recreate the schema with the real Alembic migrations (incl. 0002).
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
from sqlalchemy import select, text, update

from app.integrations.base import IntegrationError
from app.integrations.retrieval.base import ChunkToIndex, IndexRequest
from app.models import Paper, PaperChunk
from tests.modules.rag_fakes import CORPUS, HashingEmbedder

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="needs TEST_DATABASE_URL pointing at PostgreSQL + pgvector",
)


@pytest.fixture
def settings_overrides():
    return {
        "paper_pipeline_provider": "tests.modules.rag_fakes:CorpusPipeline",
        "retrieval_provider": "tests.modules.rag_fakes:FakeModelRetrievalService",
    }


async def ingest(client, headers, *arxiv_ids: str) -> dict[str, str]:
    response = await client.post(
        "/api/v1/papers/ingest",
        json={"papers": [{"arxiv_id": a} for a in arxiv_ids]},
        headers=headers,
    )
    assert response.status_code == 202, response.text
    body = response.json()
    job = (await client.get(f"/api/v1/jobs/{body['job']['id']}", headers=headers)).json()
    assert job["status"] == "succeeded", job
    return {item["reference"]["arxiv_id"]: item["paper_id"] for item in body["items"]}


# --- schema (migration 0002) ---------------------------------------------------------------------


async def test_migration_fixes_dimension_and_creates_indexes(app):
    async with app.state.engine.connect() as conn:
        column_type = await conn.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'paper_chunks'::regclass AND attname = 'embedding'"
            )
        )
        indexes = dict(
            (
                await conn.execute(
                    text(
                        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename='paper_chunks'"
                    )
                )
            ).all()
        )
    assert column_type == "vector(1024)"
    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["ix_paper_chunks_embedding_hnsw"]
    assert "to_tsvector('english'::regconfig, content)" in indexes["ix_paper_chunks_content_fts"]


# --- indexing ------------------------------------------------------------------------------------


async def test_ingest_embeds_every_chunk(client, auth_headers, app):
    ids = await ingest(client, auth_headers, "2402.03300")
    paper_id = ids["2402.03300"]

    detail = (await client.get(f"/api/v1/papers/{paper_id}", headers=auth_headers)).json()
    assert detail["processing_status"] == "ready"
    assert detail["chunk_count"] == len(CORPUS["2402.03300"]["chunks"])
    assert detail["embedded_chunk_count"] == detail["chunk_count"]

    chunks = (await client.get(f"/api/v1/papers/{paper_id}/chunks", headers=auth_headers)).json()
    assert all(c["has_embedding"] for c in chunks["items"])
    assert {c["embedding_model"] for c in chunks["items"]} == {"test-hashing-embedder"}

    async with app.state.engine.connect() as conn:
        dims = await conn.scalar(text("SELECT DISTINCT vector_dims(embedding) FROM paper_chunks"))
    assert dims == 1024


async def test_embedded_text_includes_title_and_section(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "1707.06347")
    service = app.state.integrations.retrieval
    async with app.state.session_factory() as db:
        chunk = (
            await db.scalars(
                select(PaperChunk).where(
                    PaperChunk.paper_id == uuid.UUID(ids["1707.06347"]),
                    PaperChunk.chunk_index == 0,
                )
            )
        ).one()
    expected = HashingEmbedder()._vector(
        "Proximal Policy Optimization Algorithms\n3. Clipped Surrogate Objective\n\n"
        + chunk.content
    )
    assert [round(float(v), 6) for v in chunk.embedding] == [round(v, 6) for v in expected]
    assert service.embedder.model_name == chunk.embedding_model


async def test_reindexing_overwrites_instead_of_duplicating(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "2305.18290")
    paper_id = uuid.UUID(ids["2305.18290"])
    service = app.state.integrations.retrieval
    async with app.state.session_factory() as db:
        rows = (await db.scalars(select(PaperChunk).where(PaperChunk.paper_id == paper_id))).all()
        before = {r.id: list(r.embedding) for r in rows}
    request = IndexRequest(
        paper_id=paper_id,
        chunks=[
            ChunkToIndex(chunk_id=r.id, chunk_index=r.chunk_index, content=r.content) for r in rows
        ],
    )
    result = await service.index_chunks(request)
    assert result.indexed_count == len(rows)
    assert result.embedding_model == "test-hashing-embedder"
    async with app.state.session_factory() as db:
        count = await db.scalar(
            select(text("count(*)")).select_from(PaperChunk).where(PaperChunk.paper_id == paper_id)
        )
        after = {
            r.id: list(r.embedding)
            for r in (
                await db.scalars(select(PaperChunk).where(PaperChunk.paper_id == paper_id))
            ).all()
        }
    assert count == len(rows)
    assert after.keys() == before.keys()
    assert all(
        [round(float(v), 6) for v in after[k]] == [round(float(v), 6) for v in before[k]]
        for k in before
    )


async def test_index_rejects_chunks_of_another_paper(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "2402.03300", "1707.06347")
    service = app.state.integrations.retrieval
    async with app.state.session_factory() as db:
        foreign = (
            await db.scalars(
                select(PaperChunk).where(PaperChunk.paper_id == uuid.UUID(ids["1707.06347"]))
            )
        ).first()
    with pytest.raises(IntegrationError, match="do not belong"):
        await service.index_chunks(
            IndexRequest(
                paper_id=uuid.UUID(ids["2402.03300"]),
                chunks=[ChunkToIndex(chunk_id=foreign.id, chunk_index=0, content="x")],
            )
        )


async def test_index_with_no_chunks_is_a_noop(app):
    service = app.state.integrations.retrieval
    result = await service.index_chunks(IndexRequest(paper_id=uuid.uuid4(), chunks=[]))
    assert result.indexed_count == 0


async def test_index_unknown_paper_fails_cleanly(app):
    service = app.state.integrations.retrieval
    with pytest.raises(IntegrationError, match="no longer exists"):
        await service.index_chunks(
            IndexRequest(
                paper_id=uuid.uuid4(),
                chunks=[ChunkToIndex(chunk_id=uuid.uuid4(), chunk_index=0, content="x")],
            )
        )


async def test_wrong_dimension_model_is_reported(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "2305.18290")
    service = app.state.integrations.retrieval
    service.embedder = HashingEmbedder(dim=384)
    async with app.state.session_factory() as db:
        row = (
            await db.scalars(
                select(PaperChunk).where(PaperChunk.paper_id == uuid.UUID(ids["2305.18290"]))
            )
        ).first()
    with pytest.raises(IntegrationError, match="expects 1024"):
        await service.index_chunks(
            IndexRequest(
                paper_id=row.paper_id,
                chunks=[ChunkToIndex(chunk_id=row.id, chunk_index=0, content=row.content)],
            )
        )


async def test_provider_refuses_non_postgres_database(tmp_path):
    from app.db.session import create_engine, create_session_factory
    from app.integrations.base import ProviderContext
    from tests.conftest import make_settings
    from tests.modules.rag_fakes import FakeModelRetrievalService

    settings = make_settings(f"sqlite+aiosqlite:///{tmp_path / 'x.db'}")
    engine = create_engine(settings)
    service = FakeModelRetrievalService(
        ProviderContext(settings=settings, session_factory=create_session_factory(engine))
    )
    with pytest.raises(IntegrationError, match="requires PostgreSQL"):
        await service.store.load_records([uuid.uuid4()])
    await engine.dispose()


async def test_ingest_marks_paper_ready_only_after_indexing(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "2402.03300")
    async with app.state.session_factory() as db:
        paper = await db.get(Paper, uuid.UUID(ids["2402.03300"]))
    assert paper.processing_status == "ready"
    assert paper.processing_error is None


# --- retrieval -----------------------------------------------------------------------------------

# Unambiguous for the word-overlap fake reranker (which has no stemming); real-model ranking
# quality is measured by app.modules.rag.eval, not here.
GRPO_QUERY = "How does GRPO estimate the baseline from group scores?"
INJECTION_QUERY = "reward & | ! ( ) :* <-> model'; DROP TABLE papers; --"


async def search(client, headers, query: str, **body) -> list[dict]:
    response = await client.post(
        "/api/v1/retrieval/search", json={"query": query, **body}, headers=headers
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["provider"] == {
        "integration": "retrieval",
        "name": "pgvector",
        "is_mock": False,
        "available": True,
    }
    return payload["items"]


async def test_ready_reports_the_real_provider(client):
    body = (await client.get("/ready")).json()
    retrieval = next(i for i in body["integrations"] if i["integration"] == "retrieval")
    assert retrieval == {
        "integration": "retrieval",
        "name": "pgvector",
        "is_mock": False,
        "available": True,
    }
    assert body["checks"]["migrations"]["detail"] == "0002"


async def test_hybrid_search_ranks_the_answering_chunk_first(client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    items = await search(client, auth_headers, GRPO_QUERY, top_k=5)
    top = items[0]
    assert top["content"].startswith("GRPO foregoes the critic model")
    assert top["citation"]["ref"] == 1
    assert top["citation"]["title"].startswith("DeepSeekMath")
    assert top["citation"]["arxiv_id"] == "2402.03300"
    assert top["citation"]["year"] == 2024
    assert top["citation"]["url"] == "https://arxiv.org/abs/2402.03300"
    assert top["citation"]["snippet"] in top["content"]
    assert top["metadata"]["section"] == "4.1. Group Relative Policy Optimization"
    assert top["metadata"]["page_start"] == 13
    retrieval = top["metadata"]["retrieval"]
    assert retrieval["vector_rank"] is not None and retrieval["lexical_rank"] is not None
    assert retrieval["reranked"] is True
    assert [i["citation"]["ref"] for i in items] == list(range(1, len(items) + 1))
    assert [i["score"] for i in items] == sorted((i["score"] for i in items), reverse=True)


async def test_tiny_heading_chunks_are_never_returned(client, auth_headers):
    await ingest(client, auth_headers, "2402.03300")
    items = await search(client, auth_headers, "GRPO", top_k=50, filters={"mode": "lexical"})
    assert items and all(len(i["content"]) >= 40 for i in items)


async def test_lexical_and_vector_modes(client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    lexical = await search(
        client, auth_headers, "Bradley-Terry", filters={"mode": "lexical", "rerank": False}
    )
    assert lexical[0]["content"].startswith("The Bradley-Terry model")
    assert lexical[0]["metadata"]["retrieval"]["vector_rank"] is None
    assert 0 < lexical[0]["score"] < 1

    vector = await search(
        client,
        auth_headers,
        "clipped surrogate objective trust region",
        filters={"mode": "vector", "rerank": False},
    )
    assert vector[0]["content"].startswith("PPO uses a clipped surrogate objective")
    assert vector[0]["metadata"]["retrieval"]["lexical_rank"] is None
    assert vector[0]["score"] == vector[0]["metadata"]["retrieval"]["vector_similarity"]


async def test_lexical_search_ignores_tsquery_syntax(client, auth_headers):
    await ingest(client, auth_headers, "2305.18290")
    items = await search(client, auth_headers, INJECTION_QUERY, filters={"mode": "lexical"})
    assert items  # parsed as plain words; nothing broke
    assert (await client.get("/api/v1/papers", headers=auth_headers)).json()["total"] == 1


async def test_paper_ids_restrict_results(client, auth_headers):
    ids = await ingest(client, auth_headers, *CORPUS)
    items = await search(client, auth_headers, GRPO_QUERY, paper_ids=[ids["1707.06347"]])
    assert items and {i["paper_id"] for i in items} == {ids["1707.06347"]}
    # Single-paper queries are not capped per paper.
    assert len(items) == len(CORPUS["1707.06347"]["chunks"])


async def test_year_category_source_and_section_filters(client, auth_headers):
    ids = await ingest(client, auth_headers, *CORPUS)
    query = "policy optimization baseline reward preference"

    recent = await search(client, auth_headers, query, top_k=20, filters={"year_from": 2020})
    assert recent and ids["1707.06347"] not in {i["paper_id"] for i in recent}

    old = await search(client, auth_headers, query, top_k=20, filters={"year_to": 2018})
    assert {i["paper_id"] for i in old} == {ids["1707.06347"]}

    ai = await search(client, auth_headers, query, top_k=20, filters={"categories": ["cs.AI"]})
    assert {i["paper_id"] for i in ai} == {ids["2305.18290"]}

    none = await search(client, auth_headers, query, filters={"sources": ["semantic_scholar"]})
    assert none == []

    value = await search(client, auth_headers, query, filters={"sections": ["value func"]})
    assert [i["metadata"]["section"] for i in value] == ["4. Value Function"]


async def test_max_per_paper_and_min_score(client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    capped = await search(
        client, auth_headers, "GRPO PPO DPO policy", top_k=20, filters={"max_per_paper": 1}
    )
    paper_ids = [i["paper_id"] for i in capped]
    assert len(paper_ids) == len(set(paper_ids))

    strict = await search(client, auth_headers, GRPO_QUERY, top_k=20, min_score=0.99)
    assert all(i["score"] >= 0.99 for i in strict)
    assert len(strict) < len(await search(client, auth_headers, GRPO_QUERY, top_k=20))


async def test_invalid_filters_return_400(client, auth_headers):
    response = await client.post(
        "/api/v1/retrieval/search",
        json={"query": "GRPO", "filters": {"bogus": True}},
        headers=auth_headers,
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_FILTERS"


async def test_papers_that_are_not_ready_are_excluded(app, client, auth_headers):
    ids = await ingest(client, auth_headers, "2402.03300", "1707.06347")
    async with app.state.session_factory() as db:
        paper = await db.get(Paper, uuid.UUID(ids["2402.03300"]))
        paper.processing_status = "processing"
        await db.commit()
    items = await search(client, auth_headers, GRPO_QUERY, top_k=20)
    assert items and ids["2402.03300"] not in {i["paper_id"] for i in items}


async def test_vectors_from_another_model_are_ignored(app, client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    service = app.state.integrations.retrieval
    service.embedder.model_name = "some-other-model"
    try:
        items = await search(client, auth_headers, GRPO_QUERY, top_k=20)
    finally:
        service.embedder.model_name = "test-hashing-embedder"
    assert items  # the lexical side still works
    assert all(i["metadata"]["retrieval"]["vector_rank"] is None for i in items)


async def test_queries_use_the_hnsw_and_gin_indexes(app, client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    vector = "[" + ",".join(["0.03125"] * 1024) + "]"
    async with app.state.engine.connect() as conn:
        await conn.execute(text("SET enable_seqscan = off"))
        vector_plan = "\n".join(
            (
                await conn.execute(
                    text(
                        "EXPLAIN SELECT id FROM paper_chunks "
                        f"ORDER BY embedding <=> '{vector}'::vector LIMIT 5"
                    )
                )
            ).scalars()
        )
        lexical_plan = "\n".join(
            (
                await conn.execute(
                    text(
                        "EXPLAIN SELECT id FROM paper_chunks WHERE "
                        "to_tsvector('english'::regconfig, paper_chunks.content) @@ "
                        "to_tsquery('english'::regconfig, 'grpo | baseline')"
                    )
                )
            ).scalars()
        )
    assert "ix_paper_chunks_embedding_hnsw" in vector_plan
    assert "ix_paper_chunks_content_fts" in lexical_plan


async def test_reindex_fills_missing_and_stale_vectors(app, client, auth_headers):
    from app.modules.rag.reindex import reindex

    ids = await ingest(client, auth_headers, *CORPUS)
    service = app.state.integrations.retrieval
    model = service.embedder.model_name
    total = sum(len(e["chunks"]) for e in CORPUS.values())
    async with app.state.session_factory() as db:
        await db.execute(
            update(PaperChunk)
            .where(PaperChunk.paper_id == uuid.UUID(ids["2402.03300"]))
            .values(embedding=None, embedding_model=None)
        )
        await db.execute(
            update(PaperChunk)
            .where(PaperChunk.paper_id == uuid.UUID(ids["1707.06347"]))
            .values(embedding_model="old-model")
        )
        await db.commit()

    stale = len(CORPUS["2402.03300"]["chunks"]) + len(CORPUS["1707.06347"]["chunks"])
    dry = await reindex(service, app.state.session_factory, model, dry_run=True)
    assert (dry.papers, dry.chunks, dry.indexed) == (2, stale, 0)

    report = await reindex(service, app.state.session_factory, model)
    assert (report.papers, report.indexed, report.failed_papers) == (2, stale, [])
    async with app.state.engine.connect() as conn:
        current = await conn.scalar(
            text("SELECT count(*) FROM paper_chunks WHERE embedding_model = :m"), {"m": model}
        )
    assert current == total
    assert (await reindex(service, app.state.session_factory, model)).chunks == 0

    everything = await reindex(
        service, app.state.session_factory, model, all_chunks=True, dry_run=True
    )
    assert everything.chunks == total


async def test_eval_runs_every_config_on_the_corpus(app, client, auth_headers, tmp_path):
    from app.modules.rag.eval import evaluate, format_report, load_golden

    await ingest(client, auth_headers, *CORPUS)
    golden_file = tmp_path / "golden.json"
    golden_file.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "query": "critic-free baseline from group scores",
                        "arxiv_id": "2402.03300",
                        "contains": ["group scores"],
                    },
                    {
                        "query": "preference optimization without a reward model",
                        "arxiv_id": "2305.18290",
                        "contains": ["without fitting"],
                    },
                    {"query": "not ingested", "arxiv_id": "9999.99999", "contains": ["x"]},
                ]
            }
        )
    )
    configs = ["vector", "lexical", "hybrid", "hybrid+rerank"]
    results, skipped = await evaluate(
        app.state.integrations.retrieval,
        app.state.session_factory,
        load_golden(golden_file),
        configs,
    )
    assert skipped == ["not ingested"]
    assert [r.name for r in results] == configs
    assert all(len(r.ranks) == 2 for r in results)
    assert results[-1].ranks == [1, 1]
    assert "hybrid+rerank" in format_report(results, skipped)


async def test_research_agent_cites_real_retrieval_results(client, auth_headers):
    await ingest(client, auth_headers, *CORPUS)
    response = await client.post(
        "/api/v1/research/query", json={"query": GRPO_QUERY}, headers=auth_headers
    )
    assert response.status_code == 200, response.text
    citations = response.json()["assistant_message"]["citations"]
    assert citations and citations[0]["title"].startswith("DeepSeekMath")
    assert citations[0]["chunk_id"]
