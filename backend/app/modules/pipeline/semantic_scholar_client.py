"""Semantic Scholar Academic Graph API adapter; credentials only go to this API."""

from __future__ import annotations

import json
from urllib.parse import quote

import httpx

from app.core.errors import NotFoundError
from app.integrations.base import IntegrationError
from app.integrations.paper_pipeline.base import DiscoveredPaper, PaperReference
from app.modules.pipeline.common import (
    APIClient,
    arxiv_identifier,
    clean,
    deduplicate,
    in_years,
    normalize_doi,
    parse_date,
)

S2_URL = "https://api.semanticscholar.org/graph/v1"
FIELDS = (
    "paperId,title,abstract,authors,publicationDate,year,externalIds,url,"
    "openAccessPdf,citationCount,venue,fieldsOfStudy,isOpenAccess"
)


def parse_s2_paper(data: dict) -> DiscoveredPaper:
    title = clean(data.get("title"))
    if not title:
        raise IntegrationError("Semantic Scholar returned paper metadata without a title")
    external = data.get("externalIds") or {}
    arxiv_id = external.get("ArXiv")
    if arxiv_id:
        try:
            arxiv_id = arxiv_identifier(arxiv_id)[0]
        except ValueError:
            arxiv_id = None
    pdf = data.get("openAccessPdf") or {}
    citations = data.get("citationCount")
    return DiscoveredPaper(
        title=title,
        abstract=clean(data.get("abstract")) or None,
        authors=[clean(a["name"]) for a in data.get("authors") or [] if a.get("name")],
        publication_date=parse_date(data.get("publicationDate")),
        arxiv_id=arxiv_id,
        doi=normalize_doi(external.get("DOI")),
        semantic_scholar_id=data.get("paperId"),
        source_url=data.get("url"),
        pdf_url=pdf.get("url") or None,
        source="semantic_scholar",
        citation_count=citations if isinstance(citations, int) and citations >= 0 else None,
        metadata={
            "year": data.get("year"),
            "venue": data.get("venue"),
            "fields_of_study": data.get("fieldsOfStudy") or [],
            "is_open_access": data.get("isOpenAccess"),
            "pdf_status": pdf.get("status"),
            "external_ids": external,
        },
    )


class SemanticScholarClient(APIClient):
    def __init__(self, http: httpx.AsyncClient, api_key: str | None = None) -> None:
        super().__init__(http, "Semantic Scholar", interval=1.1)
        self._headers = {"x-api-key": api_key} if api_key else {}

    async def _json(self, path: str, params: dict | None = None) -> dict:
        raw = await self.get(f"{S2_URL}/{path}", params=params, headers=self._headers)
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("error"):
                raise ValueError
            return data
        except (ValueError, TypeError):
            raise IntegrationError("Semantic Scholar returned an invalid JSON response") from None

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
        params = {"query": query, "limit": min(limit, 50), "fields": FIELDS}
        if year_from is not None or year_to is not None:
            params["year"] = f"{year_from or ''}-{year_to or ''}"
        try:
            data = await self._json("paper/search", params)
        except NotFoundError:
            # S2 returns 404 as well as {data: []} for searches with no matches.
            return []
        if not isinstance(data.get("data"), list):
            raise IntegrationError("Semantic Scholar returned an invalid search response")
        try:
            papers = [parse_s2_paper(p) for p in data["data"]]
        except (AttributeError, TypeError, ValueError):
            raise IntegrationError("Semantic Scholar returned invalid paper metadata") from None
        return deduplicate([p for p in papers if in_years(p, year_from, year_to)])[:limit]

    async def resolve(self, ref: PaperReference) -> DiscoveredPaper:
        if ref.semantic_scholar_id:
            identifier = ref.semantic_scholar_id
        elif ref.doi:
            identifier = f"DOI:{normalize_doi(ref.doi)}"
        else:
            try:
                identifier = "ARXIV:" + arxiv_identifier(ref.arxiv_id or "")[0]
            except ValueError:
                raise NotFoundError("Invalid arXiv paper identifier") from None
        data = await self._json("paper/" + quote(identifier, safe=""), {"fields": FIELDS})
        try:
            return parse_s2_paper(data)
        except (AttributeError, TypeError, ValueError):
            raise IntegrationError("Semantic Scholar returned invalid paper metadata") from None
