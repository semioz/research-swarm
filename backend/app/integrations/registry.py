"""Builds the integration services from configuration.

Provider spec (env var ``<KIND>_PROVIDER``):
  * ``mock``                       -> clearly-labelled mock implementation (dev/test only)
  * ``disabled``                   -> every call returns HTTP 503 INTEGRATION_UNAVAILABLE
  * ``package.module:ClassName``   -> your implementation; called as ``ClassName(context)``
  * empty                          -> ``mock`` in development/test, ``disabled`` in production
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.db.session import SessionFactory
from app.integrations.agent.base import (
    AgentToolkit,
    DisabledResearchAgentService,
    ResearchAgentService,
)
from app.integrations.base import IntegrationService, ProviderContext
from app.integrations.experiments.base import DisabledExperimentService, ExperimentService
from app.integrations.paper_pipeline.base import DisabledPaperPipelineService, PaperPipelineService
from app.integrations.retrieval.base import DisabledRetrievalService, RetrievalService
from app.schemas.common import ProviderInfo


class ProviderConfigError(RuntimeError):
    pass


_KINDS: dict[str, tuple[type[IntegrationService], type[IntegrationService], str]] = {
    # settings name: (base class, disabled class, mock "module:Class")
    "paper_pipeline": (
        PaperPipelineService,
        DisabledPaperPipelineService,
        "app.integrations.paper_pipeline.mock:MockPaperPipelineService",
    ),
    "retrieval": (
        RetrievalService,
        DisabledRetrievalService,
        "app.integrations.retrieval.mock:MockRetrievalService",
    ),
    "agent": (
        ResearchAgentService,
        DisabledResearchAgentService,
        "app.integrations.agent.mock:MockResearchAgentService",
    ),
    "experiment": (
        ExperimentService,
        DisabledExperimentService,
        "app.integrations.experiments.mock:MockExperimentService",
    ),
}


def _import(path: str) -> Any:
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ProviderConfigError(f"Provider '{path}' must look like 'package.module:ClassName'")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ProviderConfigError(f"Cannot import provider module '{module_name}': {exc}") from exc
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise ProviderConfigError(f"'{module_name}' has no attribute '{attr}'") from exc


def load_provider(name: str, spec: str, context: ProviderContext) -> IntegrationService:
    base_cls, disabled_cls, mock_path = _KINDS[name]
    normalized = spec.strip()
    if normalized.lower() == "disabled":
        return disabled_cls(context)
    if normalized.lower() == "mock":
        if context.settings.is_production:
            raise ProviderConfigError(f"Mock {name} provider is not allowed in production")
        normalized = mock_path

    factory = _import(normalized)
    service = factory(context)
    if not isinstance(service, base_cls):
        raise ProviderConfigError(
            f"Provider '{normalized}' must return an instance of {base_cls.__name__}"
        )
    return service


@dataclass
class Integrations:
    paper_pipeline: PaperPipelineService
    retrieval: RetrievalService
    agent: ResearchAgentService
    experiments: ExperimentService

    def toolkit(self) -> AgentToolkit:
        return AgentToolkit(
            papers=self.paper_pipeline, retrieval=self.retrieval, experiments=self.experiments
        )

    def all(self) -> list[IntegrationService]:
        return [self.paper_pipeline, self.retrieval, self.agent, self.experiments]

    def describe(self) -> list[ProviderInfo]:
        return [service.info() for service in self.all()]

    async def aclose(self) -> None:
        for service in self.all():
            await service.aclose()


def build_integrations(settings: Settings, session_factory: SessionFactory) -> Integrations:
    context = ProviderContext(settings=settings, session_factory=session_factory)
    services = {name: load_provider(name, settings.provider_spec(name), context) for name in _KINDS}
    return Integrations(
        paper_pipeline=services["paper_pipeline"],  # type: ignore[arg-type]
        retrieval=services["retrieval"],  # type: ignore[arg-type]
        agent=services["agent"],  # type: ignore[arg-type]
        experiments=services["experiment"],  # type: ignore[arg-type]
    )
