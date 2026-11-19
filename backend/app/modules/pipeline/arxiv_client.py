"""Async arXiv Atom API discovery, retaining the original search_arxiv entry point."""

from __future__ import annotations

import re
from xml.etree.ElementTree import ParseError

import httpx
from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from app.core.errors import NotFoundError
from app.integrations.base import IntegrationError
from app.integrations.paper_pipeline.base import DiscoveredPaper
from app.modules.pipeline.common import (
    APIClient,
    arxiv_identifier,
    clean,
    deduplicate,
    in_years,
    normalize_doi,
    parse_date,
)

ARXIV_URL = "https://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def parse_arxiv_xml(content: bytes) -> list[DiscoveredPaper]:
    try:
        root = ET.fromstring(content)
    except (ParseError, DefusedXmlException, ValueError, LookupError):
        raise IntegrationError("arXiv returned malformed or unsafe XML") from None
    if root.tag != f"{{{NS['atom']}}}feed":
        raise IntegrationError("arXiv returned an invalid Atom feed")
    papers = []
    for entry in root.findall("atom:entry", NS):
        url = clean(entry.findtext("atom:id", "", NS))
        if "api/errors" in url:
            raise IntegrationError("arXiv rejected the API query")
        title = clean(entry.findtext("atom:title", "", NS))
        try:
            identifier, version = arxiv_identifier(url)
        except ValueError:
            raise IntegrationError("arXiv returned an invalid paper identifier") from None
        if not title:
            raise IntegrationError("arXiv returned paper metadata without a title")
        versioned = identifier + (version or "")
        pdf_url = f"https://arxiv.org/pdf/{versioned}"
        for link in entry.findall("atom:link", NS):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                # arXiv's documented links sometimes use HTTP. Only upgrade its own host.
                candidate = link.get("href", "")
                if candidate.startswith("http://arxiv.org/"):
                    candidate = "https://" + candidate[7:]
                if candidate:
                    pdf_url = candidate
        primary = entry.find("arxiv:primary_category", NS)
        papers.append(
            DiscoveredPaper(
                title=title,
                abstract=clean(entry.findtext("atom:summary", "", NS)) or None,
                authors=[
                    name
                    for a in entry.findall("atom:author", NS)
                    if (name := clean(a.findtext("atom:name", "", NS)))
                ],
                publication_date=parse_date(entry.findtext("atom:published", "", NS)),
                arxiv_id=identifier,
                doi=normalize_doi(entry.findtext("arxiv:doi", None, NS)),
                source_url=f"https://arxiv.org/abs/{versioned}",
                pdf_url=pdf_url,
                source="arxiv",
                metadata={
                    "categories": [
                        c.get("term") for c in entry.findall("atom:category", NS) if c.get("term")
                    ],
                    "primary_category": primary.get("term") if primary is not None else None,
                    "arxiv_version": version,
                    "arxiv_versioned_id": versioned,
                    "published": entry.findtext("atom:published", None, NS),
                    "updated": entry.findtext("atom:updated", None, NS),
                    "journal_ref": clean(entry.findtext("arxiv:journal_ref", "", NS)) or None,
                    "comment": clean(entry.findtext("arxiv:comment", "", NS)) or None,
                },
            )
        )
    return deduplicate(papers)


class ArxivClient(APIClient):
    def __init__(self, http: httpx.AsyncClient) -> None:
        super().__init__(http, "arXiv", interval=3.1)

    async def search(
        self,
        query: str,
        limit: int = 5,
        *,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[DiscoveredPaper]:
        if limit <= 0:
            return []
        # Scope every term explicitly. Bare words after all: can be interpreted
        # unexpectedly by the API. Quoted phrases remain a single search term.
        terms = [
            clean(phrase or word) for phrase, word in re.findall(r'"([^"]+)"|([^\s"]+)', query)
        ]
        if not terms:
            return []
        search_query = " AND ".join(f'all:"{term}"' for term in terms)
        if year_from is not None or year_to is not None:
            search_query = (
                f"({search_query}) AND submittedDate:["
                f"{year_from or 1900}01010000 TO {year_to or 2100}12312359]"
            )
        content = await self.get(
            ARXIV_URL,
            params={
                "search_query": search_query,
                "start": 0,
                "max_results": min(limit, 50),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
        )
        return [p for p in parse_arxiv_xml(content) if in_years(p, year_from, year_to)][:limit]

    async def resolve(self, identifier: str) -> DiscoveredPaper:
        try:
            base, version = arxiv_identifier(identifier)
        except ValueError:
            raise NotFoundError("Invalid arXiv paper identifier") from None
        papers = parse_arxiv_xml(
            await self.get(ARXIV_URL, params={"id_list": base + (version or "")})
        )
        for paper in papers:
            if paper.arxiv_id == base and (
                not version or paper.metadata["arxiv_version"] == version
            ):
                return paper
        raise NotFoundError("Paper not found in arXiv")


async def search_arxiv(
    query: str, limit: int = 5, *, year_from: int | None = None, year_to: int | None = None
) -> list[dict]:
    """Backward-compatible dictionary results for the existing manual script."""
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": "research-swarm/0.1"}) as http:
        papers = await ArxivClient(http).search(query, limit, year_from=year_from, year_to=year_to)
    return [{**p.model_dump(), "published": p.metadata.get("published")} for p in papers]
