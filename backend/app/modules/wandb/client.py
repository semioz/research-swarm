"""Thin, synchronous wrapper around ``wandb.Api`` that maps W&B objects to contract models.

Every method here BLOCKS (network I/O). The service calls them through ``asyncio.to_thread``.
``wandb`` is imported lazily so the rest of the backend (and the tests) work without it.
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.core.errors import AppError, BadRequestError, NotFoundError
from app.integrations.base import IntegrationError
from app.integrations.experiments.base import (
    ExperimentProject,
    MetricPoint,
    RunDetail,
    RunListQuery,
    RunSummary,
)
from app.modules.wandb.analysis import (
    MAX_POINTS_PER_METRIC,
    clean_config,
    clean_summary,
    downsample,
    numeric_summary_keys,
    rows_to_points,
)

logger = logging.getLogger(__name__)

MAX_HISTORY_METRICS = 20
"""Upper bound on metrics fetched per run when the caller does not choose them."""
MAX_SCAN_RUNS = 1000
"""Upper bound on runs inspected while filtering by tags client-side."""
API_TIMEOUT_SECONDS = 30

_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_.\-]+$")
_NOT_FOUND_HINTS = ("not found", "could not find", "404", "does not exist")
_AUTH_HINTS = ("401", "403", "unauthorized", "permission", "api key", "authenticate")

ApiFactory = Callable[[], Any]


def default_api_factory(api_key: str) -> ApiFactory:
    """Build the real ``wandb.Api`` lazily (first call), so importing this module is cheap."""

    def factory() -> Any:
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise IntegrationError("The 'wandb' package is not installed on the server") from exc
        return wandb.Api(api_key=api_key, timeout=API_TIMEOUT_SECONDS)

    return factory


class WandbClient:
    def __init__(self, api_factory: ApiFactory) -> None:
        self._api_factory = api_factory
        self._api: Any = None

    @property
    def api(self) -> Any:
        if self._api is None:
            self._api = self._api_factory()
        return self._api

    # ---------------------------------------------------------------- projects

    def list_projects(self, entity: str | None) -> list[ExperimentProject]:
        owner = entity
        if not owner:
            with _translate_errors("W&B default entity"):
                owner = getattr(self.api, "default_entity", None)  # network call in wandb
        if not owner:
            raise IntegrationError("No W&B entity given and WANDB_ENTITY is not set")
        _check_segment(owner, "entity")
        with _translate_errors(f"W&B entity '{owner}'"):
            projects = list(self.api.projects(entity=owner))
        return [self._project(p, owner) for p in projects]

    @staticmethod
    def _project(project: Any, owner: str) -> ExperimentProject:
        name = str(_attr(project, "name"))
        entity = str(_attr(project, "entity", "entityName") or owner)
        return ExperimentProject(
            entity=entity,
            name=name,
            path=f"{entity}/{name}",
            description=_attr(project, "description"),
            url=_attr(project, "url") or f"https://wandb.ai/{entity}/{name}",
            run_count=None,  # counting runs costs an extra API round-trip per project
            updated_at=_parse_time(
                _attr(project, "updated_at", "updatedAt", "created_at", "createdAt")
            ),
        )

    # -------------------------------------------------------------------- runs

    def list_runs(self, query: RunListQuery) -> list[RunSummary]:
        filters: dict[str, Any] = {}
        if query.state:
            filters["state"] = query.state
        if query.tags:
            # Server side: runs having ANY of the tags; the "all tags" check happens below.
            filters["tags"] = {"$in": list(query.tags)}
        wanted = set(query.tags)

        with _translate_errors(f"W&B project '{query.project}'"):
            runs = self.api.runs(
                path=query.project,
                filters=filters or None,
                order="-created_at",
                per_page=min(query.limit, 100),
            )
            result: list[RunSummary] = []
            for run in itertools.islice(runs, MAX_SCAN_RUNS):
                if wanted and not wanted <= set(run.tags or []):
                    continue
                result.append(self._summary(run, query.project))
                if len(result) >= query.limit:
                    break
        return result

    def get_run(
        self,
        project: str,
        run_id: str,
        *,
        include_history: bool = True,
        metric_keys: list[str] | None = None,
    ) -> RunDetail:
        _check_project(project)
        _check_segment(run_id, "run id")
        with _translate_errors(f"Run '{run_id}' in project '{project}'"):
            run = self.api.run(f"{project}/{run_id}")
            summary = self._summary(run, project)
            history: dict[str, list[MetricPoint]] = {}
            if include_history:
                keys = (
                    metric_keys
                    or numeric_summary_keys(summary.summary_metrics)[:MAX_HISTORY_METRICS]
                )
                history = self._history(run, keys)
        return RunDetail(**summary.model_dump(), history=history)

    def _history(self, run: Any, keys: list[str]) -> dict[str, list[MetricPoint]]:
        history: dict[str, list[MetricPoint]] = {}
        for key in keys:
            # One call per key: run.history(keys=[a, b]) only returns rows where ALL keys exist,
            # which silently drops metrics logged at different steps (train vs eval).
            rows = _sampled_history(run, key)
            points = downsample(rows_to_points(rows, key))
            if points:
                history[key] = points
        return history

    @staticmethod
    def _summary(run: Any, project: str) -> RunSummary:
        raw_summary = _as_dict(getattr(run, "summary", {}))
        return RunSummary(
            id=str(run.id),
            project=project,
            name=str(getattr(run, "name", None) or run.id),
            state=str(getattr(run, "state", None) or "unknown"),
            created_at=_parse_time(getattr(run, "created_at", None)),
            tags=[str(t) for t in (getattr(run, "tags", None) or [])],
            config=clean_config(_as_dict(getattr(run, "config", {}))),
            summary_metrics=clean_summary(raw_summary),
            url=getattr(run, "url", None),
        )


# --------------------------------------------------------------------------------- helpers


class _translate_errors:
    """Map wandb/requests exceptions to the backend's error types without leaking secrets."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if exc is None or isinstance(exc, AppError) or not isinstance(exc, Exception):
            return False  # our own errors (and KeyboardInterrupt etc.) pass through unchanged
        text = str(exc).lower()
        if any(hint in text for hint in _NOT_FOUND_HINTS):
            raise NotFoundError(f"{self.what} not found") from exc
        if any(hint in text for hint in _AUTH_HINTS):
            raise IntegrationError(
                "W&B rejected the request: check WANDB_API_KEY and access to this project"
            ) from exc
        # Log the type only: wandb error texts can contain request details.
        logger.warning("W&B call failed for %s (%s)", self.what, type(exc).__name__)
        raise IntegrationError(f"W&B request failed for {self.what}") from exc


def _sampled_history(run: Any, key: str) -> list[dict[str, Any]]:
    """``run.history`` as a list of dicts, across wandb versions.

    Older SDKs take ``pandas=False``; newer ones replaced it with ``format="default"``.
    If a DataFrame still comes back, convert it to records.
    """
    common = {"samples": MAX_POINTS_PER_METRIC, "keys": [key], "x_axis": "_step"}
    try:
        rows = run.history(**common, pandas=False)
    except TypeError:
        rows = run.history(**common, format="default")
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    return list(rows or [])


def _check_segment(value: str, label: str) -> None:
    if not _SAFE_SEGMENT.match(value or ""):
        raise BadRequestError(f"Invalid W&B {label}")


def _check_project(project: str) -> None:
    entity, sep, name = (project or "").partition("/")
    if not sep:
        raise BadRequestError("W&B project must look like 'entity/project'")
    _check_segment(entity, "entity")
    _check_segment(name, "project")


def _attr(obj: Any, *names: str) -> Any:
    """Read an attribute from a wandb object, falling back to its raw ``_attrs`` dict."""
    raw = getattr(obj, "_attrs", None)
    for name in names:
        value = getattr(obj, name, None)
        if value is None and isinstance(raw, dict):
            value = raw.get(name)
        if value is not None:
            return value
    return None


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    json_dict = getattr(value, "_json_dict", None)  # wandb HTTPSummary
    if isinstance(json_dict, dict):
        return dict(json_dict)
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
