"""Research query orchestration: persistence around the ResearchAgentService call."""

from __future__ import annotations

import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import AppError, NotFoundError
from app.db.session import SessionFactory
from app.integrations.agent.base import AgentRequest, ConversationTurn, ExperimentContext
from app.integrations.base import call_integration, ensure_available
from app.integrations.registry import Integrations
from app.models import JobType, MessageRole, ResearchJob, ResearchMessage, ResearchSession, User
from app.repositories.research import ResearchRepository
from app.schemas.research import ResearchQueryRequest

logger = logging.getLogger(__name__)

_HISTORY_ROLES = {MessageRole.USER, MessageRole.ASSISTANT, MessageRole.SYSTEM}


def title_from_query(query: str, max_length: int = 80) -> str:
    first_line = query.strip().splitlines()[0].strip() if query.strip() else "Untitled research"
    return first_line if len(first_line) <= max_length else first_line[: max_length - 1] + "…"


async def submit_query(
    db: AsyncSession,
    integrations: Integrations,
    user: User,
    request: ResearchQueryRequest,
) -> tuple[ResearchSession, ResearchMessage, ResearchJob]:
    """Validate, persist the user message and create a job. Does not call the agent."""
    ensure_available(integrations.agent)
    repo = ResearchRepository(db)

    if request.session_id is not None:
        session = await repo.get_session(request.session_id, user.id)
        if session is None:
            raise NotFoundError("Research session not found")
    else:
        session = await repo.create_session(user.id, title_from_query(request.query))

    user_message = await repo.add_message(
        session.id,
        role=MessageRole.USER,
        content=request.query,
        metadata={
            "mode": request.mode,
            "paper_ids": [str(p) for p in request.paper_ids],
            "experiment": request.experiment.model_dump() if request.experiment else None,
        },
    )
    job = await repo.create_job(
        user_id=user.id,
        job_type=JobType.RESEARCH_QUERY,
        session_id=session.id,
        input={
            "query": request.query,
            "mode": request.mode,
            "paper_ids": [str(p) for p in request.paper_ids],
            "experiment": request.experiment.model_dump() if request.experiment else None,
            "user_message_id": str(user_message.id),
        },
    )
    repo.touch(session)
    await db.commit()
    return session, user_message, job


async def execute_research_job(
    session_factory: SessionFactory,
    settings: Settings,
    integrations: Integrations,
    job_id: uuid.UUID,
) -> AppError | None:
    """Run the agent for a research_query job and persist the answer.

    Returns None on success, or the error (already recorded on the job) on failure.
    Never raises, so it is safe to use as a background task.
    """
    agent = integrations.agent
    async with session_factory() as db:
        repo = ResearchRepository(db)
        job = await repo.get_job(job_id)
        if job is None or job.session_id is None:
            return NotFoundError("Research job not found")
        try:
            repo.mark_running(job)
            await db.commit()

            data = job.input
            user_message_id = uuid.UUID(data["user_message_id"])
            history = await repo.recent_messages(
                job.session_id, limit=settings.research_history_limit, exclude_id=user_message_id
            )
            agent_request = AgentRequest(
                query=data["query"],
                mode=data.get("mode", "auto"),
                user_id=job.user_id,
                session_id=job.session_id,
                history=[
                    ConversationTurn(role=m.role, content=m.content)  # type: ignore[arg-type]
                    for m in history
                    if m.role in _HISTORY_ROLES
                ],
                paper_ids=[uuid.UUID(p) for p in data.get("paper_ids", [])],
                experiment=ExperimentContext(**data["experiment"])
                if data.get("experiment")
                else None,
            )
            response = await call_integration(
                agent,
                agent.run(agent_request, integrations.toolkit()),
                timeout=settings.agent_timeout_seconds,
            )

            assistant_message = await repo.add_message(
                job.session_id,
                role=MessageRole.ASSISTANT,
                content=response.answer,
                citations=[c.model_dump(mode="json") for c in response.citations],
                metadata={
                    "provider": agent.info().model_dump(),
                    "job_id": str(job.id),
                    "steps": [s.model_dump(mode="json") for s in response.steps],
                    "recommendations": [
                        r.model_dump(mode="json") for r in response.recommendations
                    ],
                    "agent": response.metadata,
                },
            )
            session = await db.get(ResearchSession, job.session_id)
            if session is not None:
                repo.touch(session)
            repo.mark_finished(job, result={"assistant_message_id": str(assistant_message.id)})
            await db.commit()
            return None
        except Exception as exc:
            error = exc if isinstance(exc, AppError) else AppError()
            if not isinstance(exc, AppError):
                logger.exception("Research job %s crashed", job_id)
            await db.rollback()
            failed_job = await repo.get_job(job_id)
            if failed_job is not None:
                repo.mark_finished(failed_job, error=f"{error.code}: {error.message}")
                await db.commit()
            return error


async def run_research_job(
    session_factory: SessionFactory,
    settings: Settings,
    integrations: Integrations,
    job_id: uuid.UUID,
) -> None:
    await execute_research_job(session_factory, settings, integrations, job_id)
