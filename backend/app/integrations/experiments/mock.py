"""MOCK experiment service with deterministic synthetic runs (no W&B access).

All run names start with "[MOCK]" and every run carries the tag "mock".
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from statistics import fmean
from typing import Any, ClassVar

from app.core.errors import NotFoundError
from app.integrations.experiments.base import (
    ExperimentProject,
    ExperimentService,
    MetricPoint,
    MetricStats,
    RunComparison,
    RunComparisonRequest,
    RunDetail,
    RunListQuery,
    RunSummary,
)

MOCK_ENTITY = "mock-entity"
MOCK_PROJECT = "mock-grpo-vs-ppo"

_RUNS: list[dict[str, Any]] = [
    {
        "id": "mockppo1",
        "name": "[MOCK] ppo-baseline",
        "state": "finished",
        "config": {"algorithm": "ppo", "learning_rate": 3e-4, "kl_coef": 0.1, "batch_size": 64},
        "curve": {"loss": (2.0, 0.030, 0.40), "reward": (0.60, 0.020)},
    },
    {
        "id": "mockgrpo1",
        "name": "[MOCK] grpo-g8",
        "state": "finished",
        "config": {"algorithm": "grpo", "learning_rate": 1e-5, "group_size": 8, "batch_size": 64},
        "curve": {"loss": (1.8, 0.045, 0.30), "reward": (0.72, 0.030)},
    },
    {
        "id": "mockgrpo2",
        "name": "[MOCK] grpo-g16",
        "state": "running",
        "config": {"algorithm": "grpo", "learning_rate": 5e-6, "group_size": 16, "batch_size": 64},
        "curve": {"loss": (1.9, 0.040, 0.28), "reward": (0.75, 0.025)},
    },
]
_STEPS = list(range(0, 101, 10))


def _history(curve: dict[str, tuple[float, ...]]) -> dict[str, list[MetricPoint]]:
    a, k, c = curve["loss"]
    r_max, r_k = curve["reward"]
    return {
        "loss": [MetricPoint(step=s, value=round(a * math.exp(-k * s) + c, 4)) for s in _STEPS],
        "reward": [
            MetricPoint(step=s, value=round(r_max * (1 - math.exp(-r_k * s)), 4)) for s in _STEPS
        ],
    }


def _detail(project: str, raw: dict[str, Any]) -> RunDetail:
    history = _history(raw["curve"])
    return RunDetail(
        id=raw["id"],
        project=project,
        name=raw["name"],
        state=raw["state"],
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        tags=["mock"],
        config=dict(raw["config"]),
        summary_metrics={key: points[-1].value for key, points in history.items()},
        url=None,
        history=history,
    )


def _stats(points: list[MetricPoint]) -> MetricStats:
    values = [p.value for p in points if p.value is not None]
    if not values:
        return MetricStats()
    return MetricStats(
        last=values[-1], min=min(values), max=max(values), mean=round(fmean(values), 4)
    )


class MockExperimentService(ExperimentService):
    provider_name: ClassVar[str] = "mock"
    is_mock: ClassVar[bool] = True

    async def list_projects(self, entity: str | None = None) -> list[ExperimentProject]:
        owner = entity or MOCK_ENTITY
        return [
            ExperimentProject(
                entity=owner,
                name=MOCK_PROJECT,
                path=f"{owner}/{MOCK_PROJECT}",
                description="[MOCK] Synthetic project - not real W&B data",
                run_count=len(_RUNS),
                updated_at=datetime(2025, 1, 1, tzinfo=UTC),
            )
        ]

    async def list_runs(self, query: RunListQuery) -> list[RunSummary]:
        runs = [_detail(query.project, raw) for raw in _RUNS]
        if query.state:
            runs = [r for r in runs if r.state == query.state]
        if query.tags:
            runs = [r for r in runs if set(query.tags) <= set(r.tags)]
        return [RunSummary(**r.model_dump(exclude={"history"})) for r in runs[: query.limit]]

    async def get_run(
        self,
        project: str,
        run_id: str,
        *,
        include_history: bool = True,
        metric_keys: list[str] | None = None,
    ) -> RunDetail:
        for raw in _RUNS:
            if raw["id"] == run_id:
                run = _detail(project, raw)
                if not include_history:
                    run.history = {}
                elif metric_keys:
                    run.history = {k: v for k, v in run.history.items() if k in metric_keys}
                return run
        raise NotFoundError(f"Run '{run_id}' not found in project '{project}'")

    async def compare_runs(self, request: RunComparisonRequest) -> RunComparison:
        runs = [await self.get_run(request.project, run_id) for run_id in request.run_ids]

        config_keys = sorted({key for run in runs for key in run.config})
        config_diff = {
            key: {run.id: run.config.get(key) for run in runs}
            for key in config_keys
            if len({repr(run.config.get(key)) for run in runs}) > 1
        }
        metric_keys = request.metric_keys or sorted(
            set.intersection(*(set(run.history) for run in runs))
        )
        metrics = {
            key: {run.id: _stats(run.history.get(key, [])) for run in runs} for key in metric_keys
        }
        return RunComparison(
            project=request.project,
            runs=[RunSummary(**run.model_dump(exclude={"history"})) for run in runs],
            config_diff=config_diff,
            metrics=metrics,
            summary="[MOCK] Synthetic comparison generated without W&B. Not a real analysis.",
        )
