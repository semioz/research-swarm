"""Database-level behaviour: constraints, cascades, repositories."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.core.security import hash_password, verify_password
from app.models import Paper, PaperChunk, ResearchJob, ResearchMessage, ResearchSession, User
from app.repositories.research import ResearchRepository
from app.repositories.users import UserRepository


@pytest.fixture
def session_factory(app):
    return app.state.session_factory


async def test_user_email_unique(session_factory):
    async with session_factory() as db:
        await UserRepository(db).create(email="A@x.com", password_hash="h", full_name=None)
        await db.commit()
    async with session_factory() as db:
        db.add(User(email="a@x.com", password_hash="h"))
        with pytest.raises(IntegrityError):
            await db.commit()


async def test_password_hashing_roundtrip():
    hashed = hash_password("hunter2-hunter2")
    assert hashed != "hunter2-hunter2" and hashed.startswith("$argon2")
    assert verify_password("hunter2-hunter2", hashed)
    assert not verify_password("wrong", hashed)
    assert not verify_password("anything", None)
    assert not verify_password("anything", "not-a-hash")


async def test_chunk_index_unique_per_paper_and_cascade_delete(session_factory):
    async with session_factory() as db:
        paper = Paper(title="T", authors=["A"], arxiv_id="1234.5678")
        db.add(paper)
        await db.flush()
        db.add_all(
            [
                PaperChunk(paper_id=paper.id, chunk_index=0, content="a"),
                PaperChunk(paper_id=paper.id, chunk_index=1, content="b"),
            ]
        )
        await db.commit()
        paper_id = paper.id

    async with session_factory() as db:
        db.add(PaperChunk(paper_id=paper_id, chunk_index=0, content="dup"))
        with pytest.raises(IntegrityError):
            await db.commit()

    async with session_factory() as db:
        await db.delete(await db.get(Paper, paper_id))
        await db.commit()
        remaining = await db.scalar(select(func.count()).select_from(PaperChunk))
        assert remaining == 0


async def test_invalid_status_rejected_by_check_constraint(session_factory):
    async with session_factory() as db:
        db.add(Paper(title="T", authors=[], processing_status="bogus"))
        with pytest.raises(IntegrityError):
            await db.commit()


async def test_session_delete_cascades_messages_and_nulls_jobs(session_factory):
    async with session_factory() as db:
        user = await UserRepository(db).create(email="u@x.com", password_hash="h", full_name=None)
        repo = ResearchRepository(db)
        session = await repo.create_session(user.id, "s")
        await repo.add_message(session.id, role="user", content="hi", citations=[{"ref": 1}])
        job = await repo.create_job(
            user_id=user.id, job_type="research_query", input={}, session_id=session.id
        )
        await db.commit()
        session_id, job_id = session.id, job.id

    async with session_factory() as db:
        await db.delete(await db.get(ResearchSession, session_id))
        await db.commit()

    async with session_factory() as db:
        assert await db.scalar(select(func.count()).select_from(ResearchMessage)) == 0
        job = await db.get(ResearchJob, job_id)
        assert job is not None and job.session_id is None


async def test_json_columns_roundtrip(session_factory):
    async with session_factory() as db:
        paper = Paper(
            title="T",
            authors=["Ada", "Grace"],
            paper_metadata={"venue": "ICML", "categories": ["cs.LG"]},
        )
        db.add(paper)
        await db.commit()
        paper_id = paper.id

    async with session_factory() as db:
        loaded = await db.get(Paper, paper_id)
        assert loaded.authors == ["Ada", "Grace"]
        assert loaded.paper_metadata["categories"] == ["cs.LG"]
        assert loaded.processing_status == "pending"
        assert loaded.created_at is not None


async def test_embedding_column_accepts_vectors(session_factory, app):
    async with session_factory() as db:
        paper = Paper(title="T", authors=[])
        db.add(paper)
        await db.flush()
        db.add(
            PaperChunk(
                paper_id=paper.id,
                chunk_index=0,
                content="c",
                embedding=[0.1, 0.2, 0.3],
                embedding_model="test-model",
            )
        )
        await db.commit()
        chunk = (await db.scalars(select(PaperChunk))).one()
        assert [round(float(v), 3) for v in chunk.embedding] == [0.1, 0.2, 0.3]
