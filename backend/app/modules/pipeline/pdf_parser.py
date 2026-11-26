"""Bounded downloads from approved scholarly hosts and page-aware PDF extraction."""

from __future__ import annotations

import asyncio
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx
import pymupdf

from app.integrations.base import IntegrationError

# Metadata is necessary but not sufficient trust: even S2 can index hostile URLs.
# Deliberately bounded MVP coverage. Expand this reviewed list for additional publishers.
PDF_HOSTS = frozenset(
    {
        "arxiv.org",
        "export.arxiv.org",
        "aclanthology.org",
        "proceedings.mlr.press",
        "openreview.net",
        "pmc.ncbi.nlm.nih.gov",
        "europepmc.org",
        "www.europepmc.org",
        "www.nature.com",
        "nature.com",
        "www.science.org",
        "science.org",
        "link.springer.com",
        "www.cell.com",
        "journals.plos.org",
        "www.biorxiv.org",
        "www.medrxiv.org",
        "www.jmlr.org",
        "jmlr.org",
        "papers.nips.cc",
        "proceedings.neurips.cc",
        "pdfs.semanticscholar.org",
        "www.semanticscholar.org",
    }
)
MAX_PDF_BYTES = 30 * 1024 * 1024
# PyMuPDF calls must not run concurrently across worker threads.
_PARSE_LOCK = threading.Lock()


@dataclass(frozen=True)
class PDFPage:
    number: int
    text: str


@dataclass(frozen=True)
class ParsedPDF:
    pages: list[PDFPage]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


def validate_pdf_url(url: str, allowed_hosts: frozenset[str] = PDF_HOSTS) -> str:
    try:
        parsed = urlsplit(url)
        valid = (
            parsed.scheme == "https"
            and parsed.hostname in allowed_hosts
            and parsed.port in (None, 443)
            and not parsed.username
            and not parsed.password
        )
    except ValueError:
        valid = False
    if not valid:
        raise IntegrationError("PDF URL is outside the approved HTTPS scholarly hosts")
    return url


async def download_pdf(
    http: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = MAX_PDF_BYTES,
    timeout_seconds: float = 60,
    allowed_hosts: frozenset[str] = PDF_HOSTS,
) -> bytes:
    """Stream with a hard total deadline; validate every hop before sending requests."""
    try:
        async with asyncio.timeout(timeout_seconds):
            for _ in range(6):
                validate_pdf_url(url, allowed_hosts)
                async with http.stream(
                    "GET", url, follow_redirects=False, headers={"Accept": "application/pdf"}
                ) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise IntegrationError("PDF redirect has no destination")
                        url = urljoin(url, location)
                        continue
                    response.raise_for_status()
                    length = response.headers.get("content-length")
                    if length:
                        try:
                            if int(length) > max_bytes:
                                raise IntegrationError("PDF exceeds the download size limit")
                        except ValueError:
                            raise IntegrationError("Invalid PDF download size header") from None
                    content_type = response.headers.get("content-type", "").split(";")[0].lower()
                    if content_type and content_type not in (
                        "application/pdf",
                        "application/octet-stream",
                        "binary/octet-stream",
                    ):
                        raise IntegrationError("Download did not return PDF content")
                    content = bytearray()
                    async for part in response.aiter_bytes(chunk_size=65536):
                        if len(content) + len(part) > max_bytes:
                            raise IntegrationError("PDF exceeds the download size limit")
                        content.extend(part)
                    if not content.startswith(b"%PDF-"):
                        raise IntegrationError("Download has an invalid PDF signature")
                    return bytes(content)
            raise IntegrationError("PDF exceeded the redirect limit")
    except (httpx.HTTPError, TimeoutError):
        raise IntegrationError("PDF is inaccessible or its download timed out") from None


def _clean_extraction_block(text: str) -> str:
    """Repair clear drawing-label artifacts without guessing equations or table headers."""
    # Replacement glyphs contain no recoverable text; meaningful neighbouring text stays.
    text = "\n".join(" ".join(line.replace("\ufffd", " ").split()) for line in text.splitlines())
    words = text.split()
    prefix = []
    for word in words:
        stem = word.removesuffix("!")
        if (
            not word.endswith("!")
            or len(stem) < 2
            or len(set(stem)) != 1
            or not 0x1D400 <= ord(stem[0]) <= 0x1D7FF
        ):
            break
        prefix.append(unicodedata.normalize("NFKC", stem[0]))
    remainder = " ".join(words[len(prefix) :])
    if (
        len(prefix) >= 2
        and re.fullmatch(r"[A-Z][A-Za-z-]*(?:\s+[A-Z][A-Za-z-]*){1,7}", remainder)
        and not re.search(r"[=+<>≤≥∑∫−≈≠±÷×→←∝√∏]", text)
    ):
        text = " ".join([*prefix, remainder])
    # Dense table rows are ambiguous scientific data: compact them, keep every value
    # and model label, and never invent missing column headings or drop statistics.
    percentages = len(re.findall(r"\d+(?:\.\d+)?%", text))
    if words and percentages >= 3 and percentages / len(words) >= 0.5 and len(words) <= 30:
        text = " ".join(text.split())
    return text.strip()


def _normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\x00", "")
    for ligature, replacement in {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}.items():
        text = text.replace(ligature, replacement)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return _clean_extraction_block(
        "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()
    )


def parse_pdf(
    content: bytes, *, max_pages: int = 500, max_text_chars: int = 5_000_000
) -> ParsedPDF:
    """Synchronous extraction, called in a worker by the provider. No OCR fabrication."""
    if not content.startswith(b"%PDF-"):
        raise IntegrationError("Invalid PDF content")
    try:
        with _PARSE_LOCK, pymupdf.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise IntegrationError("PDF is encrypted and requires a password")
            if not 0 < len(document) <= max_pages:
                raise IntegrationError("PDF has no pages or exceeds the page limit")
            raw_pages = []
            total = 0
            # Only repeated lines in the page margins are suppressed, never body lines.
            margin_counts: Counter[str] = Counter()
            for page in document:
                blocks = page.get_text("blocks", sort=True)
                lines: list[tuple[str, bool]] = []
                seen_margins = set()
                for block in blocks:
                    if block[6] != 0:
                        continue
                    text = _normalize_text(block[4])
                    total += len(block[4])
                    if total > max_text_chars:
                        raise IntegrationError("PDF extracted text exceeds the size limit")
                    margin = (
                        block[3] < page.rect.height * 0.09 or block[1] > page.rect.height * 0.91
                    )
                    for line in text.splitlines():
                        if line:
                            lines.append((line, margin))
                            if margin:
                                seen_margins.add(line)
                    if text:
                        lines.append(("", False))  # Preserve PDF block separation.
                margin_counts.update(seen_margins)
                raw_pages.append(lines)
            threshold = max(2, (len(document) + 1) // 2)
            pages = []
            for number, lines in enumerate(raw_pages, 1):
                text = "\n".join(
                    line
                    for line, margin in lines
                    if not (
                        margin and (margin_counts[line] >= threshold or re.fullmatch(r"\d+", line))
                    )
                )
                pages.append(PDFPage(number, re.sub(r"\n{3,}", "\n\n", text).strip()))
    except IntegrationError:
        raise
    except (RuntimeError, ValueError, pymupdf.FileDataError):
        raise IntegrationError("PDF is corrupted or cannot be parsed") from None
    if not any(re.search(r"\w{2,}", p.text) for p in pages):
        raise IntegrationError("PDF contains no extractable text; OCR is required")
    return ParsedPDF(pages)
