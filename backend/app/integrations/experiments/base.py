"""Contract for the Experiment module (Developer 5: Weights & Biases).

W&B is the source of truth for runs and metrics; nothing here is persisted by the backend.
Use ``self.context.settings.wandb_api_key`` (SecretStr) for auth. Never return or log it.
"""

from __future__ import annotations

from abc import abstractmethod
from datetime import datetime
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.integrations.base import DisabledMixin, IntegrationService

ProjectPath = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", max_length=257),
]
"""W&B project path: ``entity/project``."""

RunId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.\-]+$", max_length=128)]


class ExperimentProject(BaseModel):
    entity: str
    name: str
    path: str = Field(description="'entity/name'")
    description: str | None = None
    url: str | None = None
    run_count: int | None = None
    updated_at: datetime | None = None


class RunSummary(BaseModel):
    id: str
    project: str = Field(description="'entity/project'")
    name: str
    state: str = Field(description="running | finished | crashed | failed | killed")
    created_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict, description="Hyperparameters")
    summary_metrics: dict[str, Any] = Field(default_factory=dict, description="Final metrics")
    url: str | None = None


class MetricPoint(BaseModel):
    step: int
    value: float | None


class RunDetail(RunSummary):
    history: dict[str, list[MetricPoint]] = Field(
        default_factory=dict, description="metric name -> points (downsampled)"
    )


class RunListQuery(BaseModel):
    project: ProjectPath
    state: str | None = None
    tags: list[str] = Field(default_factory=list)
    limit: int = Field(default=50, ge=1, le=200)


class RunComparisonRequest(BaseModel):
    project: ProjectPath
    run_ids: list[RunId] = Field(min_length=2, max_length=10)
    metric_keys: list[str] | None = Field(
        default=None, description="Metrics to compare (default: all shared summary metrics)"
    )

    @field_validator("run_ids")
    @classmethod
    def _unique_runs(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("run_ids must be unique")
        return value


class MetricStats(BaseModel):
    last: float | None = None
    min: float | None = None
    max: float | None = None
    mean: float | None = None


class RunComparison(BaseModel):
    project: str
    runs: list[RunSummary]
    config_diff: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="config key -> {run_id: value}, only differing keys"
    )
    metrics: dict[str, dict[str, MetricStats]] = Field(
        default_factory=dict, description="metric -> {run_id: stats}"
    )
    summary: str | None = Field(default=None, description="Short human-readable comparison")


class ExperimentService(IntegrationService):
    kind: ClassVar[str] = "experiments"

    @abstractmethod
    async def list_projects(self, entity: str | None = None) -> list[ExperimentProject]: ...

    @abstractmethod
    async def list_runs(self, query: RunListQuery) -> list[RunSummary]: ...

    @abstractmethod
    async def get_run(
        self,
        project: str,
        run_id: str,
        *,
        include_history: bool = True,
        metric_keys: list[str] | None = None,
    ) -> RunDetail:
        """Raise app.core.errors.NotFoundError if the run does not exist."""

    @abstractmethod
    async def compare_runs(self, request: RunComparisonRequest) -> RunComparison: ...


class DisabledExperimentService(DisabledMixin, ExperimentService):
    async def list_projects(self, entity: str | None = None) -> list[ExperimentProject]:
        raise self._unavailable()

    async def list_runs(self, query: RunListQuery) -> list[RunSummary]:
        raise self._unavailable()

    async def get_run(
        self,
        project: str,
        run_id: str,
        *,
        include_history: bool = True,
        metric_keys: list[str] | None = None,
    ) -> RunDetail:
        raise self._unavailable()

    async def compare_runs(self, request: RunComparisonRequest) -> RunComparison:
        raise self._unavailable()
