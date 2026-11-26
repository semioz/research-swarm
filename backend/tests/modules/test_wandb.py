"""Tests for the Dev 5 W&B provider. A fake ``wandb.Api`` is used: no network, no credentials.

Live check (optional): set WANDB_API_KEY and WANDB_TEST_PROJECT=entity/project.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.errors import BadRequestError, NotFoundError
from app.integrations.base import IntegrationError, IntegrationUnavailableError, ProviderContext
from app.integrations.experiments.base import (
    MetricPoint,
    RunComparisonRequest,
    RunDetail,
    RunListQuery,
)
from app.modules.wandb.analysis import (
    analyze_metric,
    clean_config,
    clean_summary,
    downsample,
    metric_direction,
    pick_primary_metric,
    rows_to_points,
)
from app.modules.wandb.service import WandbExperimentService

PROJECT = "team/grpo"

# ----------------------------------------------------------------------------- fake wandb


class FakeSummary:
    def __init__(self, data: dict[str, Any]) -> None:
        self._json_dict = data


class FakeRun:
    def __init__(
        self,
        run_id: str,
        *,
        state: str,
        tags: list[str],
        config: dict[str, Any],
        curves: dict[str, list[float]],
    ) -> None:
        self.id = run_id
        self.name = f"run-{run_id}"
        self.state = state
        self.tags = tags
        self.created_at = "2026-11-20T10:00:00"
        self.url = f"https://wandb.ai/{PROJECT}/runs/{run_id}"
        self.config = {"_wandb": {"internal": True}, **config}
        self._curves = curves
        summary: dict[str, Any] = {"_step": 99, "_runtime": 12.5, "media": {"_type": "image-file"}}
        summary.update({k: v[-1] for k, v in curves.items()})
        self.summary = FakeSummary(summary)
        self.history_calls: list[list[str]] = []

    def history(self, *, samples: int, keys: list[str], x_axis: str, pandas: bool) -> list[dict]:
        assert pandas is False and x_axis == "_step"
        self.history_calls.append(keys)
        (key,) = keys
        values = self._curves.get(key, [])
        rows = [{"_step": i, key: v} for i, v in enumerate(values)]
        return rows[:samples]


def _loss(start: float, rate: float, n: int = 100) -> list[float]:
    return [start * math.exp(-rate * i) + 0.2 for i in range(n)]


def _reward(top: float, rate: float, n: int = 100) -> list[float]:
    return [top * (1 - math.exp(-rate * i)) for i in range(n)]


def make_runs() -> dict[str, FakeRun]:
    return {
        "ppo1": FakeRun(
            "ppo1",
            state="finished",
            tags=["baseline", "ppo"],
            config={
                "algorithm": "ppo",
                "lr": 3e-4,
                "batch_size": 64,
                "kl_coef": {"value": 0.1, "desc": None},
            },
            curves={"train/loss": _loss(2.0, 0.05), "eval/reward": _reward(0.60, 0.08)},
        ),
        "grpo1": FakeRun(
            "grpo1",
            state="finished",
            tags=["grpo"],
            config={"algorithm": "grpo", "lr": 1e-5, "batch_size": 64, "group_size": 8},
            curves={"train/loss": _loss(1.8, 0.05), "eval/reward": _reward(0.75, 0.08)},
        ),
        "grpo2": FakeRun(
            "grpo2",
            state="crashed",
            tags=["grpo", "ablation"],
            config={"algorithm": "grpo", "lr": 1e-4, "batch_size": 64, "group_size": 16},
            curves={
                "train/loss": _loss(1.8, 0.05)[:60] + [float("nan")] + [5.0] * 10,
                "eval/reward": _reward(0.40, 0.08)[:70],
            },
        ),
    }


class FakeApi:
    default_entity = "team"

    def __init__(self) -> None:
        self.runs_data = make_runs()
        self.last_filters: Any = None

    def projects(self, entity: str) -> list[Any]:
        return [SimpleNamespace(name="grpo", entity=entity, _attrs={"description": "GRPO study"})]

    def runs(self, *, path: str, filters: Any, order: str, per_page: int) -> list[FakeRun]:
        assert path == PROJECT and order == "-created_at"
        self.last_filters = filters
        runs = list(self.runs_data.values())
        if filters and "state" in filters:
            runs = [r for r in runs if r.state == filters["state"]]
        if filters and "tags" in filters:
            wanted = set(filters["tags"]["$in"])
            runs = [r for r in runs if wanted & set(r.tags)]
        return runs

    def run(self, path: str) -> FakeRun:
        run_id = path.rsplit("/", 1)[-1]
        if path.rsplit("/", 1)[0] != PROJECT or run_id not in self.runs_data:
            raise ValueError(f"Could not find run {path}")
        return self.runs_data[run_id]


def make_service(api: Any = None, **settings: Any) -> WandbExperimentService:
    values = {"wandb_api_key": None, "wandb_entity": None, **settings}
    context = ProviderContext(settings=SimpleNamespace(**values), session_factory=None)  # type: ignore[arg-type]
    fake = api or FakeApi()
    return WandbExperimentService(context, api_factory=lambda: fake)


# ---------------------------------------------------------------------------- service


async def test_list_projects_uses_default_entity():
    projects = await make_service().list_projects()
    assert [p.path for p in projects] == ["team/grpo"]
    assert projects[0].description == "GRPO study"
    assert projects[0].url == "https://wandb.ai/team/grpo"


async def test_list_runs_filters_and_cleans():
    service = make_service()
    runs = await service.list_runs(RunListQuery(project=PROJECT))
    assert [r.id for r in runs] == ["ppo1", "grpo1", "grpo2"]
    ppo = runs[0]
    assert ppo.config == {"algorithm": "ppo", "lr": 3e-4, "batch_size": 64, "kl_coef": 0.1}
    assert set(ppo.summary_metrics) == {"train/loss", "eval/reward"}  # no _step / media
    assert ppo.created_at is not None and ppo.created_at.tzinfo is not None

    finished = await service.list_runs(RunListQuery(project=PROJECT, state="finished"))
    assert {r.id for r in finished} == {"ppo1", "grpo1"}

    # tags means "has ALL tags" (same as the mock provider)
    tagged = await service.list_runs(RunListQuery(project=PROJECT, tags=["grpo", "ablation"]))
    assert [r.id for r in tagged] == ["grpo2"]

    limited = await service.list_runs(RunListQuery(project=PROJECT, limit=1))
    assert len(limited) == 1


async def test_get_run_history_one_call_per_metric():
    api = FakeApi()
    run = await make_service(api).get_run(PROJECT, "grpo2")
    assert set(run.history) == {"train/loss", "eval/reward"}
    assert all(len(calls) == 1 for calls in api.runs_data["grpo2"].history_calls)
    loss = run.history["train/loss"]
    assert loss[60] == MetricPoint(step=60, value=None)  # NaN -> null
    assert run.summary_metrics["train/loss"] == 5.0

    only = await make_service().get_run(PROJECT, "ppo1", metric_keys=["eval/reward"])
    assert set(only.history) == {"eval/reward"}
    bare = await make_service().get_run(PROJECT, "ppo1", include_history=False)
    assert bare.history == {}


async def test_history_with_newer_wandb_signature():
    class NewStyleRun(FakeRun):
        # newer SDKs: `format=` instead of `pandas=`
        def history(self, *, samples: int, keys: list[str], x_axis: str, format: str):  # noqa: A002
            assert format == "default"
            return super().history(samples=samples, keys=keys, x_axis=x_axis, pandas=False)

    api = FakeApi()
    old = api.runs_data["ppo1"]
    api.runs_data["ppo1"] = NewStyleRun(
        "ppo1", state="finished", tags=[], config={}, curves=old._curves
    )
    run = await make_service(api).get_run(PROJECT, "ppo1")
    assert len(run.history["eval/reward"]) == 100


async def test_get_run_errors():
    with pytest.raises(NotFoundError):
        await make_service().get_run(PROJECT, "missing")
    with pytest.raises(BadRequestError):
        await make_service().get_run("no-slash", "ppo1")

    class BrokenApi(FakeApi):
        def run(self, path: str) -> FakeRun:
            raise RuntimeError("connection reset by peer")

    with pytest.raises(IntegrationError):
        await make_service(BrokenApi()).get_run(PROJECT, "ppo1")


async def test_missing_api_key_is_unavailable():
    context = ProviderContext(
        settings=SimpleNamespace(wandb_api_key=None, wandb_entity=None),  # type: ignore[arg-type]
        session_factory=None,  # type: ignore[arg-type]
    )
    service = WandbExperimentService(context)  # no factory -> real path without a key
    with pytest.raises(IntegrationUnavailableError):
        await service.list_runs(RunListQuery(project=PROJECT))


async def test_compare_runs():
    comparison = await make_service().compare_runs(
        RunComparisonRequest(project=PROJECT, run_ids=["ppo1", "grpo1", "grpo2"])
    )
    assert set(comparison.config_diff) == {"algorithm", "lr", "kl_coef", "group_size"}
    assert "batch_size" not in comparison.config_diff
    assert comparison.config_diff["kl_coef"] == {"ppo1": 0.1, "grpo1": None, "grpo2": None}
    assert set(comparison.metrics) == {"train/loss", "eval/reward"}
    reward = comparison.metrics["eval/reward"]
    assert reward["grpo1"].last == pytest.approx(0.75, abs=0.01)
    assert reward["ppo1"].max >= reward["ppo1"].mean >= reward["ppo1"].min
    summary = comparison.summary or ""
    assert "eval/reward" in summary and "run-grpo1" in summary
    assert "run-grpo2 crashed" in summary
    assert "run-grpo2 'train/loss' contains NaN/inf values" in summary
    assert all(
        not hasattr(r, "history") or "history" not in r.model_dump() for r in comparison.runs
    )


async def test_compare_runs_selected_metric():
    comparison = await make_service().compare_runs(
        RunComparisonRequest(project=PROJECT, run_ids=["ppo1", "grpo1"], metric_keys=["train/loss"])
    )
    assert set(comparison.metrics) == {"train/loss"}
    assert "lower is better" in (comparison.summary or "")


# --------------------------------------------------------------------------- analysis


def test_clean_helpers():
    assert clean_summary(
        {"a": 1, "b": float("inf"), "_x": 2, "c": {"_type": "histogram"}, "d": "ok"}
    ) == {
        "a": 1.0,
        "b": None,
        "d": "ok",
    }
    assert clean_config(
        {"_wandb": 1, "lr": {"value": 0.1, "desc": "x"}, "opt": {"name": "adam"}}
    ) == {
        "lr": 0.1,
        "opt": {"name": "adam"},
    }


def test_rows_to_points_and_downsample():
    rows = [{"_step": 2, "m": 1}, {"_step": 1, "m": 0.5}, {"_step": 2, "m": 2}, {"other": 1}]
    assert rows_to_points(rows, "m") == [
        MetricPoint(step=1, value=0.5),
        MetricPoint(step=2, value=2.0),
    ]

    points = [MetricPoint(step=i, value=float(i)) for i in range(2000)]
    thin = downsample(points, 500)
    assert len(thin) <= 500 and thin[0].step == 0 and thin[-1].step == 1999


def test_metric_direction_and_primary():
    assert metric_direction("train/loss") == "min"
    assert metric_direction("eval/perplexity") == "min"
    assert metric_direction("eval/reward") == "max"
    assert metric_direction("accuracy") == "max"
    assert pick_primary_metric(["train/loss", "train/reward", "eval/reward"]) == "eval/reward"
    assert pick_primary_metric([]) is None


def test_analyze_metric_trends():
    pts = lambda vals: [MetricPoint(step=i, value=v) for i, v in enumerate(vals)]  # noqa: E731
    assert analyze_metric("eval/reward", pts([i / 10 for i in range(30)])).trend == "improving"
    assert (
        analyze_metric("train/loss", pts([1 / (i + 1) for i in range(30)] + [0.03] * 30)).trend
        == "plateau"
    )
    rising_loss = analyze_metric("train/loss", pts([1 + i / 10 for i in range(30)]))
    assert rising_loss.trend == "worsening"

    diverged = analyze_metric("train/loss", pts(_loss(1.8, 0.05)[:60] + [None] + [5.0] * 10))
    assert any("NaN" in issue for issue in diverged.issues)
    assert any("far from its best" in issue for issue in diverged.issues)
    assert analyze_metric("x", pts([1.0, 2.0])).trend == "unknown"


def test_detail_model_round_trip():
    # The provider's output must stay valid against the shared contract.
    RunDetail(
        id="a",
        project=PROJECT,
        name="a",
        state="finished",
        history={"m": [MetricPoint(step=0, value=None)]},
    )


# ------------------------------------------------------------------------------- live


@pytest.mark.skipif(
    not (os.getenv("WANDB_API_KEY") and os.getenv("WANDB_TEST_PROJECT")),
    reason="needs WANDB_API_KEY and WANDB_TEST_PROJECT=entity/project",
)
async def test_live_wandb():  # pragma: no cover - manual check
    from pydantic import SecretStr

    context = ProviderContext(
        settings=SimpleNamespace(  # type: ignore[arg-type]
            wandb_api_key=SecretStr(os.environ["WANDB_API_KEY"]), wandb_entity=None
        ),
        session_factory=None,  # type: ignore[arg-type]
    )
    service = WandbExperimentService(context)
    project = os.environ["WANDB_TEST_PROJECT"]
    runs = await service.list_runs(RunListQuery(project=project, limit=3))
    assert runs, "project has no runs"
    detail = await service.get_run(project, runs[0].id)
    assert detail.id == runs[0].id
    if len(runs) >= 2:
        comparison = await service.compare_runs(
            RunComparisonRequest(project=project, run_ids=[r.id for r in runs[:2]])
        )
        assert comparison.summary
