"""Network-free pipeline tests using synthetic fixtures, never live scientific claims."""

from __future__ import annotations

import asyncio
from datetime import date
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest

from app.core.errors import BadRequestError, NotFoundError
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.paper_pipeline.base import (
    DiscoveredPaper,
    PaperPipelineService,
    PaperReference,
    PaperSearchQuery,
    ProcessedPaper,
)
from app.integrations.registry import load_provider
from app.modules.pipeline.arxiv_client import ArxivClient, parse_arxiv_xml, search_arxiv
from app.modules.pipeline.chunker import TOKEN, ChunkConfig, chunk_document
from app.modules.pipeline.common import APIClient, arxiv_identifier, deduplicate, in_years
from app.modules.pipeline.pdf_parser import (
    ParsedPDF,
    PDFPage,
    download_pdf,
    parse_pdf,
    validate_pdf_url,
)
from app.modules.pipeline.semantic_scholar_client import SemanticScholarClient, parse_s2_paper
from app.modules.pipeline.service import ArxivS2PipelineService
from tests.conftest import make_settings

ATOM = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2402.03300v2</id>
<title> Test\n  scientific title </title><summary> An\n abstract. </summary>
<author><name> A. Author </name></author><author><name>B. Author</name></author>
<published>2024-02-05T10:00:00Z</published><updated>2024-03-05T10:00:00Z</updated>
<link href="http://arxiv.org/pdf/2402.03300v2" title="pdf" type="application/pdf"/>
<category term="cs.AI"/><category term="cs.LG"/>
<arxiv:primary_category term="cs.AI"/><arxiv:doi>10.1234/TEST</arxiv:doi>
<arxiv:comment> 10 pages </arxiv:comment></entry></feed>"""
S2 = {
    "paperId": "a" * 40,
    "title": " Test scientific title ",
    "abstract": "An abstract.",
    "authors": [{"name": "A. Author"}],
    "publicationDate": "2024-02-05",
    "year": 2024,
    "externalIds": {"ArXiv": "2402.03300", "DOI": "https://doi.org/10.1234/test"},
    "url": "https://www.semanticscholar.org/paper/" + "a" * 40,
    "openAccessPdf": {"url": "https://arxiv.org/pdf/2402.03300", "status": "GREEN"},
    "citationCount": 42,
    "isOpenAccess": True,
    "venue": "Test venue",
    "fieldsOfStudy": ["Computer Science"],
}
SPEC = "app.modules.pipeline.service:ArxivS2PipelineService"


@pytest.fixture
async def service():
    context = ProviderContext(make_settings("sqlite+aiosqlite:///unused.db"), None)
    instance = ArxivS2PipelineService(context)
    yield instance
    await instance.aclose()


async def wire(service, handler):
    await service.http.aclose()
    service.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service.arxiv.http = service.http
    service.arxiv.interval = 0
    service.semantic_scholar.http = service.http
    service.semantic_scholar.interval = 0


def test_atom_normalization():
    (paper,) = parse_arxiv_xml(ATOM)
    assert paper.title == "Test scientific title"
    assert paper.abstract == "An abstract."
    assert paper.authors == ["A. Author", "B. Author"]
    assert paper.publication_date == date(2024, 2, 5)
    assert paper.arxiv_id == "2402.03300"
    assert paper.metadata["arxiv_version"] == "v2"
    assert paper.metadata["categories"] == ["cs.AI", "cs.LG"]
    assert paper.doi == "10.1234/TEST"
    assert paper.pdf_url == "https://arxiv.org/pdf/2402.03300v2"


@pytest.mark.parametrize(
    "payload",
    [
        b"not XML",
        b"<html/>",
        b'<?xml version="1.0" encoding="invalid-codec"?><feed/>',
        b"""<!DOCTYPE x [
<!ENTITY e SYSTEM "file:///etc/passwd">]><feed>&e;</feed>""",
    ],
)
def test_atom_invalid_and_unsafe(payload):
    with pytest.raises(IntegrationError):
        parse_arxiv_xml(payload)


def test_atom_empty_and_duplicates():
    assert parse_arxiv_xml(b'<feed xmlns="http://www.w3.org/2005/Atom"/>') == []
    entry = ATOM[ATOM.index(b"<entry>") : ATOM.index(b"</entry>") + 8]
    assert len(parse_arxiv_xml(ATOM.replace(b"</feed>", entry + b"</feed>"))) == 1


@pytest.mark.parametrize(
    "value, expected",
    [
        ("https://arxiv.org/pdf/2402.03300v3.pdf", ("2402.03300", "v3")),
        ("arXiv:hep-th/9901001v1", ("hep-th/9901001", "v1")),
        ("math.GT/0309136", ("math.GT/0309136", None)),
    ],
)
def test_identifiers(value, expected):
    assert arxiv_identifier(value) == expected


async def test_arxiv_search_parameters_and_years():
    def handler(request):
        params = request.url.params
        assert params["max_results"] == "2"
        assert 'all:"GRPO"' in params["search_query"]
        assert "submittedDate:[" in params["search_query"]
        assert "TO" in params["search_query"]
        return httpx.Response(200, content=ATOM)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        arxiv = ArxivClient(http)
        arxiv.interval = 0
        assert len(await arxiv.search("GRPO", 2, year_from=2024, year_to=2024)) == 1
        assert await arxiv.search("GRPO", 2, year_from=2025) == []
        assert await arxiv.search("GRPO", 0) == []


async def test_arxiv_resolve_version_and_missing():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=ATOM))
    ) as http:
        arxiv = ArxivClient(http)
        arxiv.interval = 0
        assert (await arxiv.resolve("2402.03300v2")).arxiv_id == "2402.03300"
        for identifier in ("2402.03300v1", "2401.99999", "invalid"):
            with pytest.raises(NotFoundError):
                await arxiv.resolve(identifier)


async def test_original_search_entry_point(monkeypatch):
    monkeypatch.setattr(ArxivClient, "search", AsyncMock(return_value=parse_arxiv_xml(ATOM)))
    (paper,) = await search_arxiv("GRPO")
    assert paper["arxiv_id"] == "2402.03300"
    assert paper["published"] == "2024-02-05T10:00:00Z"


def test_s2_metadata_and_missing_fields():
    paper = parse_s2_paper(S2)
    assert paper.citation_count == 42
    assert paper.doi == "10.1234/test"
    assert paper.pdf_url == S2["openAccessPdf"]["url"]
    assert paper.metadata["fields_of_study"] == ["Computer Science"]
    minimal = parse_s2_paper({"title": "Minimal", "year": 2021})
    assert minimal.publication_date is None
    assert minimal.authors == [] and minimal.pdf_url is None
    assert in_years(minimal, 2021, 2021)
    assert not in_years(minimal, 2022, None)
    assert not in_years(DiscoveredPaper(title="Unknown"), 2020, None)
    with pytest.raises(IntegrationError):
        parse_s2_paper({})


async def test_s2_search_and_identifiers():
    paths = []

    def handler(request):
        assert request.headers["x-api-key"] == "unit-test-key"
        paths.append(request.url.path)
        if request.url.path.endswith("/search"):
            assert request.url.params["year"] == "2024-2025"
            return httpx.Response(200, json={"data": [S2, S2]})
        return httpx.Response(200, json=S2)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = SemanticScholarClient(http, "unit-test-key")
        client.interval = 0
        assert len(await client.search("GRPO", 5, year_from=2024, year_to=2025)) == 1
        for ref in (
            PaperReference(arxiv_id="2402.03300v2"),
            PaperReference(doi="10.1234/test"),
            PaperReference(semantic_scholar_id="a" * 40),
        ):
            assert (await client.resolve(ref)).semantic_scholar_id == "a" * 40
    assert paths[1].endswith("/ARXIV:2402.03300")
    assert paths[2].endswith("/DOI:10.1234/test")


@pytest.mark.parametrize(
    "body", [{"wrong": []}, {"data": [None]}, {"data": [{"title": 3}]}, {"error": "bad"}, []]
)
async def test_s2_malformed(body):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    ) as http:
        with pytest.raises(IntegrationError):
            await SemanticScholarClient(http).search("test")


async def test_s2_missing():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(404))
    ) as http:
        client = SemanticScholarClient(http)
        client.interval = 0
        assert await client.search("absent") == []
        with pytest.raises(NotFoundError):
            await client.resolve(PaperReference(doi="10.1234/absent"))


def test_dedup_merges_complementary_and_transitive_metadata():
    arxiv = parse_arxiv_xml(ATOM)[0]
    s2 = parse_s2_paper(S2)
    distinct = DiscoveredPaper(title="Same title is not an identifier", doi="10.9/different")
    merged = deduplicate([arxiv, distinct, s2])
    assert len(merged) == 2
    assert merged[0].citation_count == 42
    assert merged[0].semantic_scholar_id == S2["paperId"]
    assert merged[0].metadata["categories"] == ["cs.AI", "cs.LG"]
    a = DiscoveredPaper(title="A", arxiv_id="2402.03300v1")
    b = DiscoveredPaper(title="B", doi="10.1/test")
    bridge = DiscoveredPaper(title="C", arxiv_id="2402.03300", doi="10.1/TEST")
    assert len(deduplicate([a, b, bridge])) == 1
    assert arxiv.citation_count is None  # input remains untouched


@pytest.mark.parametrize(
    "sources, expected",
    [
        ([], []),
        (["arxiv"], ["arxiv"]),
        (["semantic_scholar"], ["semantic_scholar"]),
        (["arxiv", "semantic_scholar", "arxiv"], ["arxiv", "semantic_scholar"]),
    ],
)
async def test_source_filtering(service, sources, expected):
    calls = []

    async def arxiv(*args, **kwargs):
        calls.append("arxiv")
        return parse_arxiv_xml(ATOM)

    async def s2(*args, **kwargs):
        calls.append("semantic_scholar")
        return [parse_s2_paper(S2)]

    service.arxiv.search = arxiv
    service.semantic_scholar.search = s2
    results = await service.search(PaperSearchQuery(query="GRPO", sources=sources, limit=1))
    assert calls == expected
    assert len(results) == bool(expected)


async def test_service_filters_year_and_invalid_range(service):
    service.arxiv.search = AsyncMock(
        return_value=[
            DiscoveredPaper(title="Old", publication_date=date(2020, 1, 1)),
            DiscoveredPaper(title="Unknown"),
            parse_arxiv_xml(ATOM)[0],
        ]
    )
    assert (
        len(
            await service.search(
                PaperSearchQuery(query="GRPO", sources=["arxiv"], year_from=2024, year_to=2025)
            )
        )
        == 1
    )
    with pytest.raises(BadRequestError):
        await service.search(PaperSearchQuery(query="GRPO", year_from=2025, year_to=2024))


def test_pdf_pages_and_noise(pdf_bytes):
    document = parse_pdf(pdf_bytes)
    assert [p.number for p in document.pages] == [1, 2, 3]
    assert "1 Introduction" in document.text
    assert "Repeated running header" not in document.text
    assert "page 3" in document.text
    assert all(not p.text.endswith(str(p.number)) for p in document.pages)


@pytest.mark.parametrize("content", [b"", b"<html>denied</html>", b"%PDF-broken"])
def test_invalid_pdf(content):
    with pytest.raises(IntegrationError):
        parse_pdf(content)


def test_image_only_and_encrypted_and_limits(pdf_bytes):
    with pymupdf.open() as document:
        document.new_page()
        blank = document.tobytes()
        encrypted = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="private")
    for content in (blank, encrypted):
        with pytest.raises(IntegrationError):
            parse_pdf(content)
    with pytest.raises(IntegrationError, match="page limit"):
        parse_pdf(pdf_bytes, max_pages=1)
    with pytest.raises(IntegrationError, match="text exceeds"):
        parse_pdf(pdf_bytes, max_text_chars=10)


async def test_download_redirect_and_signature(pdf_bytes):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/paper.pdf"})
        return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert await download_pdf(http, "https://arxiv.org/start") == pdf_bytes
    assert len(requests) == 2
    assert all("x-api-key" not in r.headers for r in requests)


@pytest.mark.parametrize(
    "url",
    [
        "http://arxiv.org/pdf/a",
        "https://localhost/a",
        "https://127.0.0.1/a",
        "https://arxiv.org.evil.test/a",
        "file:///tmp/paper.pdf",
        "https://user:password@arxiv.org/a",
        "https://arxiv.org:444/a",
        "https://[::1]/a",
    ],
)
def test_unsafe_destinations(url):
    with pytest.raises(IntegrationError):
        validate_pdf_url(url)


async def test_redirect_revalidation():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "https://127.0.0.1/internal"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(IntegrationError):
            await download_pdf(http, "https://arxiv.org/start")
    assert len(requests) == 1


@pytest.mark.parametrize(
    "status, headers, content",
    [
        (403, {}, b""),
        (200, {"content-type": "text/html"}, b"denied"),
        (200, {}, b"not PDF"),
        (200, {"content-length": "1000"}, b"%PDF-small"),
        (200, {}, b"%PDF-" + b"a" * 100),
        (200, {"content-length": "bad"}, b"%PDF-"),
    ],
)
async def test_download_validation(status, headers, content):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(status, headers=headers, content=content)
        )
    ) as http:
        with pytest.raises(IntegrationError):
            await download_pdf(http, "https://arxiv.org/test", max_bytes=50)


async def test_download_total_deadline():
    async def handler(request):
        await asyncio.sleep(0.05)
        return httpx.Response(200, content=b"%PDF-hello")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(IntegrationError, match="timed out"):
            await download_pdf(http, "https://arxiv.org/test", timeout_seconds=0.001)


def test_chunk_overlap_offsets_and_pages():
    doc = ParsedPDF(
        [
            PDFPage(1, " ".join(f"word{i}" for i in range(20))),
            PDFPage(2, " ".join(f"word{i}" for i in range(20, 40))),
        ]
    )
    chunks = chunk_document(doc, ChunkConfig(size=12, overlap=3))
    assert len(chunks) > 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert any(c.metadata["page_start"] == 1 and c.metadata["page_end"] == 2 for c in chunks)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.content.split()[-3:] == current.content.split()[:3]
    for chunk in chunks:
        meta = chunk.metadata
        assert doc.text[meta["char_start"] : meta["char_end"]] == chunk.content
        assert meta["token_count"] == len(TOKEN.findall(chunk.content)) <= 12
        assert meta["tokenizer"] == "unicode_lexical_v1"


def test_chunk_sections_short_empty_and_sentences():
    assert chunk_document(ParsedPDF([PDFPage(1, " \n \t")])) == []
    assert len(chunk_document(ParsedPDF([PDFPage(1, "Short paper.")]))) == 1
    doc = ParsedPDF(
        [PDFPage(1, "Introduction\nFirst sentence. Another sentence.\nMethods\nA method.")]
    )
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].metadata["sections"] == ["Introduction", "Methods"]
    assert all(c.content.strip() for c in chunks)
    sentences = ParsedPDF([PDFPage(1, "One two three. Four five six. Seven eight nine. End.")])
    assert chunk_document(sentences, ChunkConfig(10, 1))[0].content.endswith(".")


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, -1)])
def test_chunk_configuration(size, overlap):
    with pytest.raises(ValueError):
        ChunkConfig(size, overlap)


@pytest.mark.parametrize("mode", ["timeout", "network", "500", "429", "403"])
async def test_api_error_retry_and_redaction(mode, monkeypatch):
    calls = []
    waits = []

    async def fake_sleep(delay):
        waits.append(delay)

    monkeypatch.setattr("app.modules.pipeline.common.asyncio.sleep", fake_sleep)

    def handler(request):
        calls.append(request)
        if mode == "timeout":
            raise httpx.ReadTimeout("private-secret")
        if mode == "network":
            raise httpx.ConnectError("private-secret")
        return httpx.Response(int(mode), headers={"Retry-After": "2"}, text="private-secret")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(IntegrationError) as error:
            await APIClient(http, "test API", 0).get("https://example.test")
    assert "private-secret" not in str(error.value)
    assert len(calls) == (1 if mode == "403" else 3)
    if mode == "429":
        assert max(waits) >= 2


async def test_success_after_rate_limit(monkeypatch):
    calls = []
    monkeypatch.setattr("app.modules.pipeline.common.asyncio.sleep", AsyncMock())

    def handler(request):
        calls.append(request)
        return httpx.Response(429 if len(calls) == 1 else 200, content=b"ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert await APIClient(http, "test", 0).get("https://example.test") == b"ok"
    assert len(calls) == 2


async def test_registry_and_cleanup():
    context = ProviderContext(make_settings("sqlite+aiosqlite:///unused.db"), None)
    provider = load_provider("paper_pipeline", SPEC, context)
    assert isinstance(provider, PaperPipelineService)
    assert provider.info().name == "arxiv-s2" and provider.info().is_mock is False
    await provider.aclose()
    assert provider.http.is_closed


async def test_fetch_full_real_contract(service, pdf_bytes):
    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=ATOM)
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(200, json=S2)
        return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

    await wire(service, handler)
    processed = await service.fetch_and_process(PaperReference(arxiv_id="2402.03300v2"))
    assert isinstance(processed, ProcessedPaper)
    assert processed.paper.citation_count == 42
    assert processed.paper.metadata["page_count"] == 3
    assert processed.paper.pdf_url.endswith("v2")
    assert processed.chunks and "Scientific content" in " ".join(
        c.content for c in processed.chunks
    )
    assert [c.chunk_index for c in processed.chunks] == list(range(len(processed.chunks)))


async def test_fetch_doi_and_s2_id(service, pdf_bytes):
    data = {**S2, "externalIds": {"DOI": "10.1234/test"}}

    def handler(request):
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(200, json=data)
        return httpx.Response(200, content=pdf_bytes)

    await wire(service, handler)
    for ref in (PaperReference(doi="10.1234/test"), PaperReference(semantic_scholar_id="a" * 40)):
        assert (await service.fetch_and_process(ref)).paper.doi == "10.1234/test"


async def test_optional_s2_failure_does_not_block_arxiv(service, pdf_bytes):
    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=ATOM)
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(403)
        return httpx.Response(200, content=pdf_bytes)

    await wire(service, handler)
    assert (await service.fetch_and_process(PaperReference(arxiv_id="2402.03300"))).chunks


@pytest.mark.parametrize("kind", ["missing", "no_pdf", "bad_pdf"])
async def test_fetch_errors(service, kind):
    def handler(request):
        if kind == "missing":
            return httpx.Response(404)
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(
                200,
                json={
                    **S2,
                    "externalIds": {},
                    "openAccessPdf": None if kind == "no_pdf" else S2["openAccessPdf"],
                },
            )
        return httpx.Response(200, content=b"denied")

    await wire(service, handler)
    with pytest.raises(NotFoundError if kind == "missing" else IntegrationError):
        await service.fetch_and_process(PaperReference(semantic_scholar_id="a" * 40))


async def test_arxiv_multiword_query_and_phrases():
    queries = []

    def handler(request):
        queries.append(request.url.params["search_query"])
        return httpx.Response(200, content=ATOM)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        arxiv = ArxivClient(http)
        arxiv.interval = 0
        await arxiv.search("GRPO reinforcement learning")
        await arxiv.search('GRPO "reinforcement learning"')
        assert await arxiv.search("   ") == []
    assert queries == [
        'all:"GRPO" AND all:"reinforcement" AND all:"learning"',
        'all:"GRPO" AND all:"reinforcement learning"',
    ]


def test_arxiv_doi_alias_deduplication():
    paper = DiscoveredPaper(title="arXiv metadata", arxiv_id="2402.03300")
    alias = DiscoveredPaper(title="S2 metadata", doi="https://doi.org/10.48550/arXiv.2402.03300v2")
    assert len(deduplicate([paper, alias])) == 1


async def test_s2_metadata_survives_arxiv_api_outage(service, pdf_bytes):
    service.semantic_scholar.resolve = AsyncMock(return_value=parse_s2_paper(S2))
    service.arxiv.resolve = AsyncMock(side_effect=IntegrationError("arXiv unavailable"))
    await wire(service, lambda r: httpx.Response(200, content=pdf_bytes))
    result = await service.fetch_and_process(PaperReference(doi="10.1234/test"))
    assert result.paper.semantic_scholar_id == S2["paperId"]
    assert result.chunks


async def test_arxiv_doi_resolution_uses_arxiv_metadata(service):
    service.arxiv.resolve = AsyncMock(return_value=parse_arxiv_xml(ATOM)[0])
    service.semantic_scholar.resolve = AsyncMock()
    paper = await service._resolve(
        PaperReference(doi="https://doi.org/10.48550/arXiv.2402.03300v2")
    )
    assert paper.arxiv_id == "2402.03300"
    service.arxiv.resolve.assert_awaited_once_with("2402.03300v2")
    service.semantic_scholar.resolve.assert_not_awaited()


async def test_api_long_retry_after_and_size_limit(monkeypatch):
    monkeypatch.setattr("app.modules.pipeline.common.asyncio.sleep", AsyncMock())
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(IntegrationError, match="rate limited"):
            await APIClient(http, "test", 0).get("https://example.test")
    assert len(calls) == 1
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"a" * (5 * 1024 * 1024 + 1))
        )
    ) as http:
        with pytest.raises(IntegrationError, match="size limit"):
            await APIClient(http, "test", 0).get("https://example.test")


async def test_explicit_version_never_falls_back_to_another_revision(service):
    service.arxiv.resolve = AsyncMock(return_value=parse_arxiv_xml(ATOM)[0])
    service.semantic_scholar.resolve = AsyncMock(return_value=parse_s2_paper(S2))
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(403)

    await wire(service, handler)
    with pytest.raises(IntegrationError):
        await service.fetch_and_process(PaperReference(arxiv_id="2402.03300v2"))
    assert urls == ["https://arxiv.org/pdf/2402.03300v2"]
