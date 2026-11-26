"""Pure analysis helpers for W&B runs (no network, no wandb import).

Everything here works on the contract models from ``app.integrations.experiments.base`` so it
can be unit-tested with synthetic data and reused by the agent (Dev 4) for its own reasoning.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from statistics import fmean, pstdev
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.integrations.experiments.base import MetricPoint, MetricStats, RunDetail, RunSummary

Direction = Literal["min", "max"]
Trend = Literal["improving", "worsening", "plateau", "unknown"]

MAX_POINTS_PER_METRIC = 500
"""Contract limit for ``RunDetail.history`` (see INTEGRATION_GUIDE, Dev 5)."""

# Metric names where a *smaller* value is better. Everything else is treated as "bigger is better".
_LOWER_IS_BETTER = re.compile(
    r"(loss|error|err\b|perplexity|ppl|mse|mae|rmse|wer|cer|regret|latency|time|kl|nll|bpd|fid)",
    re.IGNORECASE,
)
# Preferred order when choosing the "headline" metric of a comparison.
_PRIMARY_HINTS = ("reward", "return", "accuracy", "acc", "f1", "score", "win_rate", "loss")


# --------------------------------------------------------------------------------------------
# Value cleaning
# --------------------------------------------------------------------------------------------


def clean_number(value: Any) -> float | None:
    """Return a finite float, or None for NaN/inf/non-numeric values (bools excluded)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def is_metric_key(key: str) -> bool:
    """W&B internal keys start with '_' (``_step``, ``_runtime``, ``_wandb``...)."""
    return bool(key) and not key.startswith("_") and not key.startswith("system/")


def clean_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Keep JSON-safe scalar summary values; drop media/histogram objects and internal keys.

    NaN/inf are kept as ``None`` (the key still exists) so a diverged run is visible.
    """
    cleaned: dict[str, Any] = {}
    for key, value in summary.items():
        if not is_metric_key(str(key)):
            continue
        if isinstance(value, bool) or isinstance(value, str):
            cleaned[str(key)] = value
        elif isinstance(value, int | float):
            cleaned[str(key)] = clean_number(value)
    return cleaned


def clean_config(config: dict[str, Any]) -> dict[str, Any]:
    """Drop W&B internal keys and unwrap the legacy ``{"value": x, "desc": ...}`` format."""
    cleaned: dict[str, Any] = {}
    for key, value in config.items():
        if str(key).startswith("_"):
            continue
        if isinstance(value, dict) and set(value) <= {"value", "desc"} and "value" in value:
            value = value["value"]
        cleaned[str(key)] = value
    return cleaned


def numeric_summary_keys(summary: dict[str, Any]) -> list[str]:
    return sorted(
        k
        for k, v in summary.items()
        if is_metric_key(k)
        and not isinstance(v, bool | str)
        and (v is None or isinstance(v, int | float))
    )


# --------------------------------------------------------------------------------------------
# History helpers
# --------------------------------------------------------------------------------------------


def downsample(
    points: Sequence[MetricPoint], max_points: int = MAX_POINTS_PER_METRIC
) -> list[MetricPoint]:
    """Evenly thin a series to ``max_points`` while always keeping the first and last point."""
    if max_points < 2 or len(points) <= max_points:
        return list(points)
    last = len(points) - 1
    indices = sorted({round(i * last / (max_points - 1)) for i in range(max_points)})
    return [points[i] for i in indices]


def rows_to_points(rows: Iterable[dict[str, Any]], key: str) -> list[MetricPoint]:
    """Convert W&B history rows (``{"_step": 3, key: 0.5}``) to sorted, de-duplicated points."""
    by_step: dict[int, float | None] = {}
    for row in rows:
        if key not in row:
            continue
        step = row.get("_step")
        if isinstance(step, bool) or not isinstance(step, int | float):
            continue
        by_step[int(step)] = clean_number(row[key])
    return [MetricPoint(step=s, value=v) for s, v in sorted(by_step.items())]


def metric_stats(points: Sequence[MetricPoint], fallback_last: Any = None) -> MetricStats:
    values = [p.value for p in points if p.value is not None]
    if not values:
        last = clean_number(fallback_last)
        return MetricStats(last=last, min=last, max=last, mean=last)
    return MetricStats(
        last=values[-1],
        min=min(values),
        max=max(values),
        mean=round(fmean(values), 6),
    )


# --------------------------------------------------------------------------------------------
# Trend / health analysis
# --------------------------------------------------------------------------------------------


def metric_direction(key: str) -> Direction:
    return "min" if _LOWER_IS_BETTER.search(key) else "max"


class MetricTrend(BaseModel):
    """How one metric of one run behaved. Useful for the agent and for the comparison summary."""

    metric: str
    direction: Direction
    trend: Trend
    best: float | None = None
    best_step: int | None = None
    last: float | None = None
    issues: list[str] = Field(default_factory=list)


def analyze_metric(key: str, points: Sequence[MetricPoint]) -> MetricTrend:
    direction = metric_direction(key)
    valid = [p for p in points if p.value is not None]
    issues: list[str] = []
    if len(valid) < len(points):
        issues.append("contains NaN/inf values")
    if len(valid) < 4:
        last = valid[-1].value if valid else None
        return MetricTrend(
            metric=key, direction=direction, trend="unknown", last=last, issues=issues
        )

    values = [p.value for p in valid]  # type: ignore[misc]
    pick = min if direction == "min" else max
    best_value = pick(values)
    best_point = next(p for p in valid if p.value == best_value)
    last = values[-1]
    span = max(values) - min(values)

    # Trend = normalized slope over the last 30% of the run.
    tail = values[max(0, int(len(values) * 0.7)) :]
    if len(tail) < 3:
        tail = values[-3:]
    slope = _slope(tail)
    rel_change = (slope * (len(tail) - 1)) / span if span > 0 else 0.0
    if abs(rel_change) < 0.02:
        trend: Trend = "plateau"
    elif (rel_change < 0) == (direction == "min"):
        trend = "improving"
    else:
        trend = "worsening"

    if span > 0:
        # Ended far away from its best value -> instability / divergence.
        gap = abs(last - best_value) / span
        if gap > 0.5:
            issues.append(
                f"ended far from its best value (best {best_value:.4g} at step {best_point.step})"
            )
        # Jumpy curve: typical step-to-step change is large relative to the whole range.
        diffs = [b - a for a, b in zip(values, values[1:], strict=False)]
        if len(diffs) >= 5 and pstdev(diffs) / span > 0.25:
            issues.append("very noisy curve")

    return MetricTrend(
        metric=key,
        direction=direction,
        trend=trend,
        best=best_value,
        best_step=best_point.step,
        last=last,
        issues=issues,
    )


def analyze_run(run: RunDetail) -> list[MetricTrend]:
    """Trend report for every metric in ``run.history``."""
    return [analyze_metric(key, points) for key, points in sorted(run.history.items())]


def _slope(values: Sequence[float]) -> float:
    n = len(values)
    mean_x = (n - 1) / 2
    mean_y = fmean(values)
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0:
        return 0.0
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom


# --------------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------------


def config_diff(runs: Sequence[RunSummary]) -> dict[str, dict[str, Any]]:
    """config key -> {run_id: value}, only for keys whose values differ between runs."""
    keys = sorted({key for run in runs for key in run.config})
    return {
        key: {run.id: run.config.get(key) for run in runs}
        for key in keys
        if len({repr(run.config.get(key)) for run in runs}) > 1
    }


def pick_primary_metric(keys: Sequence[str]) -> str | None:
    if not keys:
        return None
    lowered = {k: k.lower() for k in keys}
    for hint in _PRIMARY_HINTS:
        # Prefer eval/val metrics over train ones when both exist.
        matches = [k for k in keys if hint in lowered[k]]
        if matches:
            evals = [k for k in matches if lowered[k].startswith(("eval", "val", "test"))]
            return sorted(evals or matches)[0]
    return sorted(keys)[0]


def summarize_comparison(
    runs: Sequence[RunDetail],
    metrics: dict[str, dict[str, MetricStats]],
    diff: dict[str, dict[str, Any]],
) -> str:
    """Short, human-readable comparison (a few sentences, no markdown)."""
    names = {run.id: run.name or run.id for run in runs}
    parts: list[str] = []

    primary = pick_primary_metric(list(metrics))
    if primary:
        direction = metric_direction(primary)
        ranked = [
            (run_id, stats.last)
            for run_id, stats in metrics[primary].items()
            if stats.last is not None
        ]
        ranked.sort(key=lambda item: item[1], reverse=direction == "max")
        if len(ranked) >= 2:
            better = "higher" if direction == "max" else "lower"
            best_id, best_val = ranked[0]
            worst_id, worst_val = ranked[-1]
            parts.append(
                f"On '{primary}' ({better} is better) the best run is {names[best_id]} "
                f"({best_val:.4g}) and the weakest is {names[worst_id]} ({worst_val:.4g})."
            )
        elif ranked:
            parts.append(f"Only {names[ranked[0][0]]} reports '{primary}'.")
    else:
        parts.append("The runs share no numeric metrics to compare.")

    if diff:
        shown = ", ".join(list(diff)[:6])
        extra = f" (+{len(diff) - 6} more)" if len(diff) > 6 else ""
        parts.append(f"Config differs in: {shown}{extra}.")
    else:
        parts.append("The runs have identical configs.")

    notes: list[str] = []
    for run in runs:
        if run.state in {"crashed", "failed", "killed"}:
            notes.append(f"{names[run.id]} {run.state}")
        elif run.state == "running":
            notes.append(f"{names[run.id]} is still running")
        for key in metrics:
            if key not in run.history:
                continue
            report = analyze_metric(key, run.history[key])
            if key == primary and report.trend in {"improving", "worsening"}:
                notes.append(f"{names[run.id]} is still {report.trend} on '{key}'")
            for issue in report.issues:
                notes.append(f"{names[run.id]} '{key}' {issue}")
    if notes:
        parts.append("Notes: " + "; ".join(notes[:8]) + ".")
    return " ".join(parts)
