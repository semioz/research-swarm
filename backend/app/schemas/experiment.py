from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, computed_field

from app.integrations.experiments.base import (
    ExperimentProject,
    RunComparison,
    RunComparisonRequest,
    RunDetail,
    RunSummary,
)
from app.schemas.common import ORMModel, ProviderInfo

Slug = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_.\-]+$", min_length=1, max_length=128)
]


class ProjectListResponse(BaseModel):
    items: list[ExperimentProject]
    provider: ProviderInfo


class RunListResponse(BaseModel):
    project: str
    items: list[RunSummary]
    provider: ProviderInfo


class RunDetailResponse(BaseModel):
    run: RunDetail
    provider: ProviderInfo


ExperimentCompareRequest = RunComparisonRequest


class ExperimentCompareResponse(BaseModel):
    comparison: RunComparison
    provider: ProviderInfo


class ConnectionCreate(BaseModel):
    provider: Literal["wandb"] = "wandb"
    entity: Slug
    project: Slug
    display_name: str | None = Field(default=None, max_length=255)


class ConnectionOut(ORMModel):
    id: uuid.UUID
    provider: str
    entity: str
    project: str
    display_name: str | None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def path(self) -> str:
        return f"{self.entity}/{self.project}"
