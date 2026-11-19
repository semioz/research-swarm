"""Developer 2 provider. Returns data only; backend owns persistence and indexing."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import ClassVar

import httpx

from app.core.errors import BadRequestError, NotFoundError
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.paper_pipeline.base import (
    DiscoveredPaper,
    PaperPipelineService,
    PaperReference,
    PaperSearchQuery,
    ProcessedPaper,
)
from app.modules.pipeline.arxiv_client import ArxivClient
from app.modules.pipeline.chunker import ChunkConfig, chunk_document
from app.modules.pipeline.common import arxiv_identifier, deduplicate, in_years, normalize_doi
from app.modules.pipeline.pdf_parser import download_pdf, parse_pdf
from app.modules.pipeline.semantic_scholar_client import SemanticScholarClient

logger = logging.getLogger(__name__)
S2_SEARCH_TIMEOUT_SECONDS = 15.0


class ArxivS2PipelineService(PaperPipelineService):
    provider_name: ClassVar[str] = "arxiv-s2"

    def __init__(self, context: ProviderContext) -> None:
        super().__init__(context)
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(30, connect=10),
            limits=httpx.Limits(max_connections=5, max_keepalive_connections=3),
            headers={"User-Agent": "research-swarm/0.1 (scientific research copilot)"},
            follow_redirects=False,
        )
        self.arxiv = ArxivClient(self.http)
        key = context.settings.semantic_scholar_api_key
        self.semantic_scholar = SemanticScholarClient(
            self.http, key.get_secret_value() if key else None
        )
        self.chunk_config = ChunkConfig()

    async def aclose(self) -> None:
        await self.http.aclose()

    async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]:
        if query.year_from and query.year_to and query.year_from > query.year_to:
            raise BadRequestError("year_from must be <= year_to")
        papers = []
        s2_error: IntegrationError | None = None
        for source in dict.fromkeys(query.sources):
            client = self.arxiv if source == "arxiv" else self.semantic_scholar
            try:
                if source == "semantic_scholar":
                    # Bound optional discovery so an unavailable S2 cannot exhaust
                    # the backend's timeout after arXiv has already succeeded.
                    async with asyncio.timeout(S2_SEARCH_TIMEOUT_SECONDS):
                        found = await client.search(
                            query.query,
                            query.limit,
                            year_from=query.year_from,
                            year_to=query.year_to,
                        )
                else:
                    found = await client.search(
                        query.query, query.limit, year_from=query.year_from, year_to=query.year_to
                    )
            except TimeoutError:
                if source != "semantic_scholar":
                    raise
                s2_error = IntegrationError("Semantic Scholar search timed out")
                continue
            except IntegrationError as exc:
                if source != "semantic_scholar":
                    raise
                s2_error = exc
                continue
            papers.extend(found)
        papers = deduplicate([p for p in papers if in_years(p, query.year_from, query.year_to)])
        if s2_error:
            if not any(p.source == "arxiv" for p in papers):
                raise s2_error
            logger.warning("Semantic Scholar search unavailable; returning available arXiv results")
            for paper in papers:
                paper.metadata["search_warnings"] = [
                    {
                        "source": "semantic_scholar",
                        "code": s2_error.code,
                        "message": "Semantic Scholar unavailable; arXiv results returned",
                    }
                ]
        return papers[: query.limit]

    async def _resolve(self, ref: PaperReference) -> DiscoveredPaper:
        arxiv_id = ref.arxiv_id
        doi = normalize_doi(ref.doi)
        if not arxiv_id and doi:
            match = re.fullmatch(r"10\.48550/arxiv\.(.+)", doi, re.I)
            if match:
                arxiv_id = match[1]
        if arxiv_id:
            # Do not substitute another version if a version was explicitly requested.
            return await self.arxiv.resolve(arxiv_id)
        paper = await self.semantic_scholar.resolve(ref)
        if paper.arxiv_id:
            try:
                arxiv_paper = await self.arxiv.resolve(paper.arxiv_id)
            except (NotFoundError, IntegrationError):
                pass
            else:
                paper = deduplicate([arxiv_paper, paper])[0]
        return paper

    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        paper = await self._resolve(ref)
        candidates = [paper.pdf_url] if paper.pdf_url else []
        # Optional S2 enrichment / alternate OA PDF. arXiv works without S2 availability.
        if paper.arxiv_id and not paper.semantic_scholar_id:
            try:
                extra = await self.semantic_scholar.resolve(PaperReference(arxiv_id=paper.arxiv_id))
            except (NotFoundError, IntegrationError):
                extra = None
            if extra:
                paper = deduplicate([paper, extra])[0]
                if extra.pdf_url:
                    candidates.append(extra.pdf_url)
        if paper.arxiv_id:
            base, version = arxiv_identifier(
                ref.arxiv_id or paper.metadata.get("arxiv_versioned_id") or paper.arxiv_id
            )
            candidates.insert(0, f"https://arxiv.org/pdf/{base}{version or ''}")
            if version:
                # S2 identifies the work, not a specific revision. Never mix revision content.
                candidates = [url for url in candidates if url == candidates[0]]
        if not candidates:
            raise IntegrationError("Paper has no available open-access PDF")
        last_error: IntegrationError | None = None
        for url in dict.fromkeys(candidates):
            try:
                content = await download_pdf(self.http, url)
                document = await asyncio.to_thread(parse_pdf, content)
            except IntegrationError as exc:
                last_error = exc
                continue
            chunks = await asyncio.to_thread(chunk_document, document, self.chunk_config)
            if not chunks:
                raise IntegrationError("PDF produced no usable text chunks")
            paper.pdf_url = url
            paper.metadata.update(
                {
                    "page_count": len(document.pages),
                    "extracted_characters": len(document.text),
                    "text_extractor": "pymupdf",
                }
            )
            return ProcessedPaper(paper=paper, chunks=chunks)
        raise IntegrationError(
            "No usable open-access PDF: " + (last_error.message if last_error else "unavailable")
        )
