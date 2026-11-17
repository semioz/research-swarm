from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import JobStatus, ResearchJob, ResearchMessage, ResearchSession


class ResearchRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # --- sessions -----------------------------------------------------------------------------

    async def create_session(self, user_id: uuid.UUID, title: str) -> ResearchSession:
        session = ResearchSession(user_id=user_id, title=title)
        self.db.add(session)
        await self.db.flush()
        return session

    async def get_session(
        self, session_id: uuid.UUID, user_id: uuid.UUID, *, with_messages: bool = False
    ) -> ResearchSession | None:
        stmt = select(ResearchSession).where(
            ResearchSession.id == session_id, ResearchSession.user_id == user_id
        )
        if with_messages:
            stmt = stmt.options(selectinload(ResearchSession.messages))
        return (await self.db.scalars(stmt)).first()

    async def list_sessions(
        self, user_id: uuid.UUID, *, offset: int, limit: int
    ) -> tuple[Sequence[ResearchSession], int]:
        total = await self.db.scalar(
            select(func.count())
            .select_from(ResearchSession)
            .where(ResearchSession.user_id == user_id)
        )
        rows = await self.db.scalars(
            select(ResearchSession)
            .where(ResearchSession.user_id == user_id)
            .order_by(ResearchSession.updated_at.desc(), ResearchSession.id)
            .offset(offset)
            .limit(limit)
        )
        return rows.all(), int(total or 0)

    async def delete_session(self, session: ResearchSession) -> None:
        await self.db.delete(session)

    @staticmethod
    def touch(session: ResearchSession) -> None:
        session.updated_at = datetime.now(UTC)

    # --- messages -----------------------------------------------------------------------------

    async def add_message(
        self,
        session_id: uuid.UUID,
        *,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchMessage:
        message = ResearchMessage(
            session_id=session_id,
            role=role,
            content=content,
            citations=citations or [],
            message_metadata=metadata or {},
        )
        self.db.add(message)
        await self.db.flush()
        return message

    async def get_message(self, message_id: uuid.UUID) -> ResearchMessage | None:
        return await self.db.get(ResearchMessage, message_id)

    async def recent_messages(
        self, session_id: uuid.UUID, *, limit: int, exclude_id: uuid.UUID | None = None
    ) -> list[ResearchMessage]:
        if limit <= 0:
            return []
        stmt = select(ResearchMessage).where(ResearchMessage.session_id == session_id)
        if exclude_id is not None:
            stmt = stmt.where(ResearchMessage.id != exclude_id)
        rows = await self.db.scalars(stmt.order_by(ResearchMessage.created_at.desc()).limit(limit))
        return list(reversed(rows.all()))

    # --- jobs ---------------------------------------------------------------------------------

    async def create_job(
        self,
        *,
        user_id: uuid.UUID,
        job_type: str,
        input: dict[str, Any],
        session_id: uuid.UUID | None = None,
    ) -> ResearchJob:
        job = ResearchJob(
            user_id=user_id,
            session_id=session_id,
            job_type=job_type,
            status=JobStatus.QUEUED,
            input=input,
        )
        self.db.add(job)
        await self.db.flush()
        return job

    async def get_job(
        self, job_id: uuid.UUID, user_id: uuid.UUID | None = None
    ) -> ResearchJob | None:
        job = await self.db.get(ResearchJob, job_id)
        if job is None or (user_id is not None and job.user_id != user_id):
            return None
        return job

    async def list_jobs(
        self, user_id: uuid.UUID, *, offset: int, limit: int
    ) -> tuple[Sequence[ResearchJob], int]:
        total = await self.db.scalar(
            select(func.count()).select_from(ResearchJob).where(ResearchJob.user_id == user_id)
        )
        rows = await self.db.scalars(
            select(ResearchJob)
            .where(ResearchJob.user_id == user_id)
            .order_by(ResearchJob.created_at.desc(), ResearchJob.id)
            .offset(offset)
            .limit(limit)
        )
        return rows.all(), int(total or 0)

    @staticmethod
    def mark_running(job: ResearchJob) -> None:
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(UTC)

    @staticmethod
    def mark_finished(
        job: ResearchJob, *, result: dict[str, Any] | None = None, error: str | None = None
    ) -> None:
        job.status = JobStatus.FAILED if error else JobStatus.SUCCEEDED
        job.result = result
        job.error = error
        job.finished_at = datetime.now(UTC)
