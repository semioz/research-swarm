"""Opt-in live API/PG verification with an outer transaction that always rolls back.

Run directly, never through the schema-resetting fixtures in tests/conftest.py:
    python -m tests.modules.postgres_smoke
Requires an already migrated PostgreSQL database. No DDL or existing row updates.
"""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.config import Settings
from app.main import create_app
from app.models import Paper, PaperChunk, ResearchJob, User


async def counts(connection) -> dict[str, int]:
    return {
        model.__tablename__: int(await connection.scalar(select(func.count()).select_from(model)))
        for model in (User, Paper, PaperChunk, ResearchJob)
    }


async def verify() -> dict:
    settings = Settings()
    if not settings.database_url.startswith("postgresql+"):
        raise RuntimeError("This verifier requires PostgreSQL")
    if settings.provider_spec("paper_pipeline") != (
        "app.modules.pipeline.service:ArxivS2PipelineService"
    ):
        raise RuntimeError("Select the real pipeline before running this verifier")
    # All other integrations are intentionally the existing mocks for this pipeline-only check.
    settings = settings.model_copy(
        update={
            "app_env": "test",
            "retrieval_provider": "mock",
            "agent_provider": "mock",
            "experiment_provider": "mock",
            "log_level": "WARNING",
        }
    )
    application = create_app(settings)
    engine = application.state.engine
    report = {}
    verification_email = f"pipeline-verify-{uuid.uuid4().hex}@example.com"
    try:
        async with engine.connect() as connection:
            version = int(await connection.scalar(text("SHOW server_version_num")))
            assert version // 10000 == 16, version
            vector = await connection.scalar(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            assert vector
            revisions = set(
                (
                    await connection.execute(text("SELECT version_num FROM alembic_version"))
                ).scalars()
            )
            heads = set(ScriptDirectory.from_config(Config("alembic.ini")).get_heads())
            assert revisions == heads, (revisions, heads)
            await connection.rollback()  # Close the read-only inspection's implicit transaction.
            baseline = await counts(connection)
            await connection.rollback()
            outer = await connection.begin()
            factory = async_sessionmaker(
                # Request dependency cleanup can overlap background tasks. Joining the
                # outer transaction without per-session savepoints prevents a closing
                # request session from undoing its background task's completed writes.
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="rollback_only",
            )
            application.state.session_factory = factory
            pipeline = application.state.integrations.paper_pipeline
            assert pipeline.info().is_mock is False
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=application), base_url="http://verification"
                ) as client:
                    registration = await client.post(
                        "/api/v1/auth/register",
                        json={
                            "email": verification_email,
                            "password": uuid.uuid4().hex,
                        },
                    )
                    assert registration.status_code == 201, registration.text
                    headers = {"Authorization": f"Bearer {registration.json()['access_token']}"}
                    response = await client.post(
                        "/api/v1/papers/search",
                        headers=headers,
                        json={
                            "query": "GRPO reinforcement learning",
                            "sources": ["arxiv"],
                            "limit": 5,
                            "year_from": 2024,
                        },
                    )
                    assert response.status_code == 200, response.text
                    search = response.json()
                    assert search["items"] and not search["provider"]["is_mock"]
                    reference = None
                    for candidate in search["items"]:
                        if candidate["paper_id"] is None and candidate["arxiv_id"]:
                            # Only ingest a fresh reference; preserve existing papers.
                            reference = {"arxiv_id": candidate["arxiv_id"]}
                            break
                    assert reference, "No fresh arXiv paper in this search; existing rows preserved"
                    response = await client.post(
                        "/api/v1/papers/ingest", headers=headers, json={"papers": [reference]}
                    )
                    assert response.status_code == 202, response.text
                    ingest = response.json()
                    assert ingest["items"][0]["action"] == "queued", ingest
                    paper_id = ingest["items"][0]["paper_id"]
                    job = (
                        await client.get(f"/api/v1/jobs/{ingest['job']['id']}", headers=headers)
                    ).json()
                    assert job["status"] == "succeeded", job
                    response = await client.get(f"/api/v1/papers/{paper_id}", headers=headers)
                    assert response.status_code == 200, response.text
                    paper = response.json()
                    assert paper["processing_status"] == "ready", paper
                    assert paper["source"] == "arxiv" and paper["authors"] and paper["abstract"]
                    assert paper["publication_date"] and paper["pdf_url"]
                    assert paper["chunk_count"] > 0 and paper["embedded_chunk_count"] == 0
                    stored_id = uuid.UUID(paper_id)
                    stored_paper = (
                        (
                            await connection.execute(
                                select(Paper.__table__).where(Paper.id == stored_id)
                            )
                        )
                        .mappings()
                        .one()
                    )
                    assert stored_paper["title"] == paper["title"]
                    stored_chunks = (
                        (
                            await connection.execute(
                                select(PaperChunk.__table__)
                                .where(PaperChunk.paper_id == stored_id)
                                .order_by(PaperChunk.chunk_index)
                            )
                        )
                        .mappings()
                        .all()
                    )
                    assert len(stored_chunks) == paper["chunk_count"]
                    assert all(
                        c["content"].strip() and c["metadata"]["page_start"] for c in stored_chunks
                    )
                    indices, chunk_ids = [], []
                    page_size = 7
                    for page in range(1, (paper["chunk_count"] + page_size - 1) // page_size + 2):
                        response = await client.get(
                            f"/api/v1/papers/{paper_id}/chunks",
                            headers=headers,
                            params={"page": page, "page_size": page_size},
                        )
                        assert response.status_code == 200, response.text
                        data = response.json()
                        assert data["total"] == len(stored_chunks)
                        assert data["page"] == page and data["page_size"] == page_size
                        indices.extend(c["chunk_index"] for c in data["items"])
                        chunk_ids.extend(c["id"] for c in data["items"])
                    assert indices == list(range(len(stored_chunks))), indices
                    assert len(set(chunk_ids)) == len(stored_chunks)
                    assert chunk_ids == [str(c["id"]) for c in stored_chunks]
                    duplicate = await client.post(
                        "/api/v1/papers/ingest",
                        headers=headers,
                        json={"papers": [reference, reference]},
                    )
                    assert duplicate.status_code == 202, duplicate.text
                    assert all(
                        item["action"] == "skipped"
                        and item["reason"] == "already_ingested"
                        and item["paper_id"] == paper_id
                        for item in duplicate.json()["items"]
                    )
                    assert await connection.scalar(select(func.count()).select_from(Paper)) == (
                        baseline["papers"] + 1
                    )
                    assert (await counts(connection))["paper_chunks"] == (
                        baseline["paper_chunks"] + len(stored_chunks)
                    )
                    report = {
                        "postgresql_server_version_num": version,
                        "pgvector_version": vector,
                        "alembic_revisions": sorted(revisions),
                        "provider": pipeline.info().model_dump(),
                        "search_results": len(search["items"]),
                        "arxiv_id": reference["arxiv_id"],
                        "paper_title": paper["title"],
                        "processing_status": paper["processing_status"],
                        "stored_chunks": len(stored_chunks),
                        "pagination": "passed (page_size=7)",
                        "duplicate_ingestion": "skipped; same paper and chunks",
                        "embedded_chunks": paper["embedded_chunk_count"],
                    }
            finally:
                await outer.rollback()
            after = await counts(connection)
            assert after == baseline, (baseline, after)
            assert not await connection.scalar(
                select(User.id).where(User.email == verification_email)
            )
            report["rollback"] = "verified; original row counts unchanged"
            report["original_row_counts"] = baseline
            return report
    finally:
        await application.state.integrations.aclose()
        await engine.dispose()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(verify()), indent=2))
