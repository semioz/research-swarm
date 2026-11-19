"""Normalization and bounded, rate-limited HTTP shared by discovery clients."""

from __future__ import annotations

import asyncio
import math
import re
import time
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import unquote

import httpx

from app.core.errors import NotFoundError
from app.integrations.base import IntegrationError
from app.integrations.paper_pipeline.base import DiscoveredPaper


def clean(value: str | None) -> str:
    return " ".join((value or "").split())


def arxiv_identifier(value: str) -> tuple[str, str | None]:
    value = unquote(value.strip())
    value = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "", value)
    value = re.sub(r"^arxiv:", "", value, flags=re.I).removesuffix(".pdf")
    match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-zA-Z-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?", value)
    if not match:
        raise ValueError("Invalid arXiv identifier")
    return match[1], match[2]


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", unquote(value.strip()), flags=re.I
    )


def parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value[:10]) if value else None
    except (ValueError, TypeError):
        return None


def in_years(paper: DiscoveredPaper, year_from: int | None, year_to: int | None) -> bool:
    # A year alone is retained in metadata; never fabricate a January 1 publication date.
    year = paper.publication_date.year if paper.publication_date else paper.metadata.get("year")
    if year_from is None and year_to is None:
        return True
    return (
        isinstance(year, int)
        and (year_from is None or year >= year_from)
        and (year_to is None or year <= year_to)
    )


def identifiers(paper: DiscoveredPaper) -> set[str]:
    keys = set()
    if paper.arxiv_id:
        keys.add("arxiv:" + arxiv_identifier(paper.arxiv_id)[0].lower())
    if paper.doi:
        doi = normalize_doi(paper.doi) or ""
        keys.add("doi:" + doi.lower())
        alias = re.fullmatch(r"10\.48550/arxiv\.(.+)", doi, re.I)
        if alias:
            try:
                keys.add("arxiv:" + arxiv_identifier(alias[1])[0].lower())
            except ValueError:
                pass
    if paper.semantic_scholar_id:
        keys.add("s2:" + paper.semantic_scholar_id.lower())
    return keys


def deduplicate(papers: list[DiscoveredPaper]) -> list[DiscoveredPaper]:
    """Merge identifier-connected records, including transitive cross-source matches."""
    groups: list[DiscoveredPaper] = []
    for paper in papers:
        matches = [p for p in groups if identifiers(p) & identifiers(paper)]
        if not matches:
            groups.append(paper.model_copy(deep=True))
            continue
        target = matches[0]
        for other in [*matches[1:], paper]:
            for field in (
                "abstract",
                "authors",
                "publication_date",
                "arxiv_id",
                "doi",
                "semantic_scholar_id",
                "source_url",
                "pdf_url",
                "citation_count",
            ):
                if getattr(target, field) is None or getattr(target, field) == []:
                    setattr(target, field, getattr(other, field))
            target.metadata = {**other.metadata, **target.metadata}
            if other is not paper:
                groups.remove(other)
    return groups


def retry_after_seconds(value: str) -> float:
    """Parse delay seconds or an HTTP date; malformed/non-finite values mean no delay."""
    try:
        delay = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            delay = (when - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return 0.0
    return max(0.0, delay) if math.isfinite(delay) else 0.0


class APIClient:
    def __init__(self, http: httpx.AsyncClient, name: str, interval: float) -> None:
        self.http = http
        self.name = name
        self.interval = interval
        self._lock = asyncio.Lock()
        self._last_request = 0.0
        self._blocked_until = 0.0

    async def get(
        self, url: str, *, params: dict | None = None, headers: dict | None = None
    ) -> bytes:
        async with self._lock:
            for attempt in range(3):
                now = time.monotonic()
                delay = max(
                    0, self.interval - (now - self._last_request), self._blocked_until - now
                )
                if delay > 20:
                    raise IntegrationError(f"{self.name} is unavailable or rate limited")
                await asyncio.sleep(delay)
                self._last_request = time.monotonic()
                retry_after = 0.0
                try:
                    async with self.http.stream(
                        "GET", url, params=params, headers=headers, follow_redirects=False
                    ) as response:
                        if response.status_code == 404:
                            raise NotFoundError(f"Paper not found in {self.name}")
                        if response.status_code == 429 or response.status_code in (
                            500,
                            502,
                            503,
                            504,
                        ):
                            retry_after = retry_after_seconds(
                                response.headers.get("Retry-After", "0")
                            )
                            self._blocked_until = time.monotonic() + retry_after
                            # Do not retry earlier than a long server-mandated cooldown.
                            if retry_after > 20 or attempt == 2:
                                raise IntegrationError(
                                    f"{self.name} is unavailable or rate limited"
                                )
                        else:
                            response.raise_for_status()
                            body = bytearray()
                            async for part in response.aiter_bytes(chunk_size=65536):
                                if len(body) + len(part) > 5 * 1024 * 1024:
                                    raise IntegrationError(
                                        f"{self.name} response exceeds size limit"
                                    )
                                body.extend(part)
                            self._blocked_until = 0.0
                            return bytes(body)
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                    if attempt == 2:
                        raise IntegrationError(f"{self.name} request failed or timed out") from None
                except httpx.HTTPError:
                    raise IntegrationError(
                        f"{self.name} returned an unsuccessful HTTP response"
                    ) from None
                await asyncio.sleep(max(2**attempt, retry_after))
        raise IntegrationError(f"{self.name} request failed")
