"""Developer 5 provider: Weights & Biases experiment analysis.

Enable with ``EXPERIMENT_PROVIDER=app.modules.wandb.service:WandbExperimentService`` and set
``WANDB_API_KEY`` (+ optionally ``WANDB_ENTITY``) in the repo-root ``.env``.
W&B stays the source of truth: nothing is persisted here.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

from app.integrations.base import IntegrationUnavailableError, ProviderContext
from app.integrations.experiments.base import (
    ExperimentProject,
    ExperimentService,
    RunComparison,
    RunComparisonRequest,
    RunDetail,
    RunListQuery,
    RunSummary,
)
from app.modules.wandb.analysis import (
    config_diff,
    metric_stats,
    numeric_summary_keys,
    summarize_comparison,
)
from app.modules.wandb.client import (
    MAX_HISTORY_METRICS,
    ApiFactory,
    WandbClient,
    default_api_factory,
)


class WandbExperimentService(ExperimentService):
    provider_name: ClassVar[str] = "wandb"

    def __init__(self, context: ProviderContext, api_factory: ApiFactory | None = None) -> None:
        super().__init__(context)
        if api_factory is None:
            key = context.settings.wandb_api_key
            secret = key.get_secret_value() if key else ""
            api_factory = default_api_factory(secret) if secret else _missing_key
        self.client = WandbClient(api_factory)
        # wandb.Api is not documented as thread-safe: serialize calls into it.
        self._lock = asyncio.Lock()

    async def _call(self, func, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        async with self._lock:
            return await asyncio.to_thread(func, *args, **kwargs)

    async def list_projects(self, entity: str | None = None) -> list[ExperimentProject]:
        return await self._call(
            self.client.list_projects, entity or self.context.settings.wandb_entity
        )

    async def list_runs(self, query: RunListQuery) -> list[RunSummary]:
        return await self._call(self.client.list_runs, query)

    async def get_run(
        self,
        project: str,
        run_id: str,
        *,
        include_history: bool = True,
        metric_keys: list[str] | None = None,
    ) -> RunDetail:
        return await self._call(
            self.client.get_run,
            project,
            run_id,
            include_history=include_history,
            metric_keys=metric_keys,
        )

    async def compare_runs(self, request: RunComparisonRequest) -> RunComparison:
        return await self._call(self._compare_sync, request)

    def _compare_sync(self, request: RunComparisonRequest) -> RunComparison:
        # 1) summaries only, to decide which metrics are shared
        summaries = [
            self.client.get_run(request.project, run_id, include_history=False)
            for run_id in request.run_ids
        ]
        if request.metric_keys:
            keys = list(dict.fromkeys(request.metric_keys))
        else:
            shared = set.intersection(
                *(set(numeric_summary_keys(r.summary_metrics)) for r in summaries)
            )
            keys = sorted(shared)[:MAX_HISTORY_METRICS]

        # 2) history for just those metrics
        runs = [
            self.client.get_run(request.project, run.id, include_history=True, metric_keys=keys)
            if keys
            else run
            for run in summaries
        ]
        metrics = {
            key: {
                run.id: metric_stats(run.history.get(key, []), run.summary_metrics.get(key))
                for run in runs
            }
            for key in keys
        }
        diff = config_diff(runs)
        return RunComparison(
            project=request.project,
            runs=[RunSummary(**run.model_dump(exclude={"history"})) for run in runs],
            config_diff=diff,
            metrics=metrics,
            summary=summarize_comparison(runs, metrics, diff),
        )


def _missing_key() -> None:
    raise IntegrationUnavailableError(
        "W&B is not configured: set WANDB_API_KEY on the server",
        details={"integration": "experiments"},
    )
