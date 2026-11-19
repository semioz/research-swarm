"""Source degradation, retry cooldowns and lossless chunk coverage regressions."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from unittest.mock import AsyncMock

import httpx
import pytest

from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.paper_pipeline.base import PaperSearchQuery
from app.modules.pipeline import common
from app.modules.pipeline.chunker import TOKEN, ChunkConfig, chunk_document
from app.modules.pipeline.common import APIClient, retry_after_seconds
from app.modules.pipeline.pdf_parser import ParsedPDF, PDFPage
from app.modules.pipeline.service import ArxivS2PipelineService
from tests.conftest import make_settings
from tests.modules.test_pipeline import ATOM, parse_arxiv_xml


@pytest.fixture
async def pipeline():
    service = ArxivS2PipelineService(
        ProviderContext(make_settings("sqlite+aiosqlite:///unused.db"), None)
    )
    yield service
    await service.aclose()


@pytest.mark.parametrize("sources", [["arxiv", "semantic_scholar"], ["semantic_scholar", "arxiv"]])
async def test_arxiv_survives_s2_failure_in_either_order(pipeline, sources):
    original = parse_arxiv_xml(ATOM)
    pipeline.arxiv.search = AsyncMock(return_value=original)
    pipeline.semantic_scholar.search = AsyncMock(side_effect=IntegrationError("S2 rate limited"))
    result = await pipeline.search(PaperSearchQuery(query="GRPO", sources=sources))
    assert result[0].arxiv_id == "2402.03300"
    assert result[0].metadata["search_warnings"][0]["code"] == "INTEGRATION_ERROR"
    assert "search_warnings" not in original[0].metadata
    pipeline.arxiv.search.assert_awaited_once()
    pipeline.semantic_scholar.search.assert_awaited_once()


@pytest.mark.parametrize("sources", [["semantic_scholar"], ["arxiv", "semantic_scholar"]])
async def test_failed_s2_without_actual_arxiv_results_still_raises(pipeline, sources):
    pipeline.arxiv.search = AsyncMock(return_value=[])
    pipeline.semantic_scholar.search = AsyncMock(side_effect=IntegrationError("S2 rate limited"))
    with pytest.raises(IntegrationError, match="S2 rate limited"):
        await pipeline.search(PaperSearchQuery(query="GRPO", sources=sources))


async def test_arxiv_failure_keeps_existing_error_contract(pipeline):
    pipeline.arxiv.search = AsyncMock(side_effect=IntegrationError("arXiv unavailable"))
    with pytest.raises(IntegrationError, match="arXiv unavailable"):
        await pipeline.search(PaperSearchQuery(query="GRPO"))


async def test_optional_s2_search_has_a_total_time_budget(pipeline, monkeypatch):
    import asyncio

    monkeypatch.setattr("app.modules.pipeline.service.S2_SEARCH_TIMEOUT_SECONDS", 0.001)
    pipeline.arxiv.search = AsyncMock(return_value=parse_arxiv_xml(ATOM))
    cancelled = False

    async def unavailable(*args, **kwargs):
        nonlocal cancelled
        try:
            await asyncio.sleep(5)
        finally:
            cancelled = True

    pipeline.semantic_scholar.search = unavailable
    result = await pipeline.search(PaperSearchQuery(query="GRPO"))
    assert result and cancelled
    with pytest.raises(IntegrationError, match="timed out"):
        await pipeline.search(PaperSearchQuery(query="GRPO", sources=["semantic_scholar"]))


@pytest.mark.parametrize(
    "value, delay", [("3", 3), ("0", 0), ("-5", 0), ("bad", 0), ("nan", 0), ("inf", 0), ("-inf", 0)]
)
def test_retry_after_delta_values(value, delay):
    assert retry_after_seconds(value) == delay


def test_retry_after_http_dates(monkeypatch):
    fixed = datetime(2026, 11, 20, 0, 0, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(common, "datetime", Clock)
    assert retry_after_seconds(format_datetime(fixed + timedelta(seconds=12), usegmt=True)) == 12
    assert retry_after_seconds(format_datetime(fixed - timedelta(seconds=12), usegmt=True)) == 0
    assert retry_after_seconds("Fri, 20 Nov 2026 00:00:12") == 12  # Tolerate absent timezone.


async def test_long_server_cooldown_is_retained_across_calls(monkeypatch):
    monkeypatch.setattr(common.asyncio, "sleep", AsyncMock())
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        upstream = APIClient(http, "Semantic Scholar", 0)
        for _ in range(2):
            with pytest.raises(IntegrationError, match="rate limited"):
                await upstream.get("https://api.semanticscholar.org/test")
    assert len(requests) == 1


async def test_backoff_is_bounded_and_stops_after_three_attempts(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(common.asyncio, "sleep", sleep)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(IntegrationError):
            await APIClient(http, "Semantic Scholar", 0).get("https://api.semanticscholar.org/test")
    assert len(requests) == 3
    assert [call.args[0] for call in sleep.call_args_list if call.args[0] > 0] == [1, 2]


async def test_retry_after_http_date_is_honoured_by_http_client(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(common.asyncio, "sleep", sleep)
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            when = format_datetime(datetime.now(UTC) + timedelta(seconds=10), usegmt=True)
            return httpx.Response(429, headers={"Retry-After": when})
        return httpx.Response(200, content=b"ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert await APIClient(http, "S2", 0).get("https://api.semanticscholar.org/test") == b"ok"
    assert len(requests) == 2
    assert any(8 <= call.args[0] <= 10 for call in sleep.call_args_list)


@pytest.mark.parametrize(
    "config", [ChunkConfig(), ChunkConfig(24, 4), ChunkConfig(8, 7), ChunkConfig(8, 0)]
)
def test_every_scientific_token_is_covered_across_sections_and_pages(config):
    paragraph = " ".join(f"gradient{i} αᵢ=β²+γ/2; p<0.05. ∑ᵢxᵢ≈1." for i in range(130))
    document = ParsedPDF(
        [
            PDFPage(1, "Abstract\nA scientific finding.\n1 Introduction\n" + paragraph[:1400]),
            PDFPage(2, paragraph[1400:] + "\n2 Methods\n" + paragraph),
            PDFPage(3, "3 Results\nConfidence interval: [0.1, 0.2].\nReferences\nA citation."),
        ]
    )
    chunks = chunk_document(document, config)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.content.strip() for c in chunks)
    positions = {match.start() for match in TOKEN.finditer(document.text)}
    covered = set()
    for chunk in chunks:
        metadata = chunk.metadata
        start, end = metadata["char_start"], metadata["char_end"]
        assert document.text[start:end] == chunk.content
        matches = list(TOKEN.finditer(chunk.content))
        assert metadata["token_count"] == len(matches) <= config.size
        covered.update(start + match.start() for match in matches)
        assert 1 <= metadata["page_start"] <= metadata["page_end"] <= 3
    assert covered == positions  # Headings, formulas and all body tokens survive.
    assert {c.metadata["section"] for c in chunks} >= {
        "Abstract",
        "1 Introduction",
        "2 Methods",
        "3 Results",
        "References",
    }
    assert any(c.metadata["page_start"] < c.metadata["page_end"] for c in chunks)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        if previous.metadata["section"] != current.metadata["section"]:
            assert current.metadata["overlap_tokens"] == 0
            continue
        if config.overlap:
            left = TOKEN.findall(previous.content)[-config.overlap :]
            right = TOKEN.findall(current.content)[: config.overlap]
            assert left == right
            assert current.metadata["overlap_tokens"] == config.overlap
