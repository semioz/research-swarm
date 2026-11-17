"""Contract for the Research Agent module (Developer 4: LangGraph orchestration).

The backend validates the request, persists the conversation, then calls
``ResearchAgentService.run(request, tools)``. The agent uses ``tools`` (the same pipeline /
retrieval / experiment services the API uses) and returns a structured ``AgentResponse``.
The agent must not write to the research_* tables; the backend persists its output.
"""

from __future__ import annotations

import uuid
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from app.integrations.base import DisabledMixin, IntegrationService
from app.integrations.experiments.base import ExperimentService, ProjectPath, RunId
from app.integrations.paper_pipeline.base import PaperPipelineService
from app.integrations.retrieval.base import RetrievalService
from app.schemas.common import Citation

ResearchMode = Literal[
    "auto", "discovery", "paper_analysis", "experiment_analysis", "recommendation"
]


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ExperimentContext(BaseModel):
    project: ProjectPath
    run_ids: list[RunId] = Field(default_factory=list, max_length=20)


class AgentRequest(BaseModel):
    query: str
    mode: ResearchMode = "auto"
    user_id: uuid.UUID
    session_id: uuid.UUID
    history: list[ConversationTurn] = Field(
        default_factory=list, description="Previous turns, oldest first (excludes `query`)"
    )
    paper_ids: list[uuid.UUID] = Field(default_factory=list)
    experiment: ExperimentContext | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """One visible reasoning / tool step (shown in the UI as the agent's trace)."""

    type: Literal["plan", "tool_call", "reasoning", "synthesis"]
    name: str
    summary: str
    tool: str | None = None
    input: dict[str, Any] | None = None
    output_summary: str | None = None
    duration_ms: int | None = None


class Recommendation(BaseModel):
    title: str
    description: str
    hypothesis: str | None = None
    suggested_experiment: dict[str, Any] | None = Field(
        default=None, description="e.g. config changes to try"
    )
    confidence: Literal["low", "medium", "high"] | None = None
    citation_refs: list[int] = Field(default_factory=list, description="Citation.ref values")


class AgentResponse(BaseModel):
    answer: str = Field(description="Markdown; cite sources with [n] matching Citation.ref")
    citations: list[Citation] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict, description="model name, tokens, ...")


@dataclass(frozen=True)
class AgentToolkit:
    """Backend-provided tools the agent may call."""

    papers: PaperPipelineService
    retrieval: RetrievalService
    experiments: ExperimentService


class ResearchAgentService(IntegrationService):
    kind: ClassVar[str] = "agent"

    @abstractmethod
    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        """Answer the research query. Raise IntegrationError on LLM/provider failure."""


class DisabledResearchAgentService(DisabledMixin, ResearchAgentService):
    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        raise self._unavailable()
