from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

from app.integrations.agent.base import ExperimentContext, ResearchMode
from app.schemas.common import Citation, ORMModel, ProviderInfo

JobStatusLiteral = Literal["queued", "running", "succeeded", "failed"]
JobTypeLiteral = Literal["research_query", "paper_ingest"]


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=255)


class SessionOut(ORMModel):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(ORMModel):
    id: uuid.UUID
    session_id: uuid.UUID
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("message_metadata", "metadata"),
        description="provider, steps, recommendations, ...",
    )
    created_at: datetime


class SessionDetail(SessionOut):
    messages: list[MessageOut]


class JobOut(ORMModel):
    id: uuid.UUID
    job_type: JobTypeLiteral
    status: JobStatusLiteral
    session_id: uuid.UUID | None
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ResearchQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000, examples=["Find recent advances in GRPO."])
    session_id: uuid.UUID | None = Field(
        default=None, description="Omit to start a new session (titled from the query)"
    )
    mode: ResearchMode = "auto"
    paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=50)
    experiment: ExperimentContext | None = None
    background: bool = Field(
        default=False,
        description="true -> return 202 immediately and poll GET /api/v1/jobs/{job.id}",
    )

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class ResearchQueryResponse(BaseModel):
    session_id: uuid.UUID
    job: JobOut
    user_message: MessageOut
    assistant_message: MessageOut | None = Field(
        description="null while a background job is still running"
    )
    provider: ProviderInfo
