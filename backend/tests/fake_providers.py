"""Test-only providers, loaded through the same dotted-path mechanism teammates will use
(e.g. AGENT_PROVIDER=tests.fake_providers:FailingAgent)."""

from __future__ import annotations

import asyncio
from typing import ClassVar

from app.integrations.agent.base import (
    AgentRequest,
    AgentResponse,
    AgentToolkit,
    ResearchAgentService,
)
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.paper_pipeline.base import PaperReference, ProcessedPaper
from app.integrations.paper_pipeline.mock import MockPaperPipelineService
from app.schemas.common import Citation


class FailingAgent(ResearchAgentService):
    provider_name: ClassVar[str] = "failing"

    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        raise RuntimeError("LLM exploded (secret=sk-should-not-leak)")


class UpstreamErrorAgent(ResearchAgentService):
    provider_name: ClassVar[str] = "upstream-error"

    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        raise IntegrationError("LLM provider returned 429", details={"integration": "agent"})


class SlowAgent(ResearchAgentService):
    provider_name: ClassVar[str] = "slow"

    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        await asyncio.sleep(5)
        raise AssertionError("should have timed out")


class EchoAgent(ResearchAgentService):
    """Records the request so tests can inspect what the backend sent to the agent."""

    provider_name: ClassVar[str] = "echo"
    last_request: ClassVar[AgentRequest | None] = None

    async def run(self, request: AgentRequest, tools: AgentToolkit) -> AgentResponse:
        EchoAgent.last_request = request
        return AgentResponse(
            answer=f"echo: {request.query} [1]",
            citations=[Citation(ref=1, title="Some paper", arxiv_id="2402.03300")],
        )


class FailingPipeline(MockPaperPipelineService):
    provider_name: ClassVar[str] = "failing-pipeline"

    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        raise IntegrationError("arXiv returned 503")


def not_a_service(context: ProviderContext) -> object:
    return object()
