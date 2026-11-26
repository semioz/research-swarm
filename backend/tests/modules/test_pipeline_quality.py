"""Regressions from real RAG ingestion review; no network or database services."""

from __future__ import annotations

import re

import httpx
import pymupdf
import pytest

from app.modules.pipeline.arxiv_client import ArxivClient
from app.modules.pipeline.chunker import TOKEN, ChunkConfig, _headings, chunk_document
from app.modules.pipeline.pdf_parser import ParsedPDF, PDFPage, _normalize_text, parse_pdf
from tests.modules.test_pipeline import ATOM

FALSE_HEADINGS = [
    "2018. ISBN 978-1-57735-800-8.",
    "X. Yue, X. Qu, G. Zhang, Y. Fu, W. Huang",
    "1. Train a FastText Model",
]


@pytest.mark.parametrize("line", FALSE_HEADINGS)
def test_reported_false_headings_are_retained_as_content(line):
    text = f"1 Introduction\n\nExplanatory body.\n\n{line}\n\nAdditional scientific text."
    assert [h.label for h in _headings(text)] == ["1 Introduction"]
    chunks = chunk_document(ParsedPDF([PDFPage(1, text)]))
    assert line in "\n".join(c.content for c in chunks)


def test_references_suppress_title_like_citations_until_explicit_appendix():
    text = (
        "1 Introduction\nA body.\nReferences\n\n"
        "2. Learning Language Models\n\nSome citation.\n\n"
        "3 Methods\nCitation title that happens to resemble a section.\n"
        + "\n".join(FALSE_HEADINGS)
        + "\nAppendix A. Additional Results\nMore scientific content."
    )
    assert [h.label for h in _headings(text)] == [
        "1 Introduction",
        "References",
        "Appendix A. Additional Results",
    ]
    chunks = chunk_document(ParsedPDF([PDFPage(1, text)]))
    assert any("References" in c.metadata["sections"] for c in chunks)


@pytest.mark.parametrize(
    "title",
    [
        "2 Methods",
        "3.1 Experimental Setup",
        "I. Introduction",
        "IV. Results",
        "4 Train-Time Scaling",
        "3.2 Optimizing the Group Relative Objective",
    ],
)
def test_legitimate_numbered_sections_remain(title):
    assert [h.label for h in _headings(f"Some prose.\n\n{title}\n\nScientific body.")] == [title]


def test_numbered_list_sequence_not_mistaken_for_sections():
    text = "A list:\n\n1. First Item\n\n2. Second Item\n\n3. Third Item\n\nEnd."
    assert _headings(text) == []


def assert_text_coverage(document, chunks, size=800):
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    expected = {m.start() for m in TOKEN.finditer(document.text)}
    actual = set()
    for chunk in chunks:
        meta = chunk.metadata
        assert chunk.content.strip()
        assert document.text[meta["char_start"] : meta["char_end"]] == chunk.content
        assert meta["token_count"] == len(TOKEN.findall(chunk.content)) <= size
        actual.update(meta["char_start"] + m.start() for m in TOKEN.finditer(chunk.content))
    assert expected == actual


def test_parent_heading_merged_forward_with_body_and_cross_page_metadata():
    document = ParsedPDF(
        [
            PDFPage(1, "3 Methods"),
            PDFPage(2, "3.1 Training\n" + " ".join(f"word{i}" for i in range(180))),
        ]
    )
    chunks = chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].metadata["section"] == "3.1 Training"
    assert chunks[0].metadata["sections"] == ["3 Methods", "3.1 Training"]
    assert chunks[0].metadata["page_start"] == 1 and chunks[0].metadata["page_end"] == 2
    assert_text_coverage(document, chunks)


def test_tiny_final_section_merges_without_exceeding_800_tokens():
    document = ParsedPDF(
        [
            PDFPage(
                1,
                "1 Introduction\n"
                + " ".join(f"term{i}" for i in range(800))
                + "\n2 Conclusions\nA finding.",
            )
        ]
    )
    chunks = chunk_document(document)
    assert_text_coverage(document, chunks)
    assert all(c.metadata["token_count"] >= 80 for c in chunks)
    assert "2 Conclusions" in chunks[-1].metadata["sections"]
    assert "A finding." in chunks[-1].content


def test_short_sections_and_heading_only_document_never_lose_content():
    document = ParsedPDF([PDFPage(1, "Introduction\nA result.\nMethods\nA method.")])
    chunks = chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].metadata["sections"] == ["Introduction", "Methods"]
    assert_text_coverage(document, chunks)
    # A document with no body anywhere cannot be merged with nonexistent content.
    only_heading = ParsedPDF([PDFPage(1, "Introduction")])
    assert_text_coverage(only_heading, chunk_document(only_heading))


def test_zero_overlap_rebalances_tiny_tail_with_bounded_sizes():
    document = ParsedPDF([PDFPage(1, " ".join(f"term{i}" for i in range(805)))])
    chunks = chunk_document(document, ChunkConfig(overlap=0))
    assert_text_coverage(document, chunks)
    assert min(c.metadata["token_count"] for c in chunks) >= 80
    assert all(c.metadata["overlap_tokens"] == 0 for c in chunks)


def test_numeric_table_row_is_compacted_without_erasing_benchmark_data():
    row = "4%\n72.0%\n84.3%\nDeepSeekMath-RL 7B\n86.7%"
    cleaned = _normalize_text(row)
    assert cleaned == "4% 72.0% 84.3% DeepSeekMath-RL 7B 86.7%"
    assert re.findall(r"\d+(?:\.\d+)?%", cleaned) == re.findall(r"\d+(?:\.\d+)?%", row)


def test_reported_doubled_drawing_labels_are_normalized():
    assert _normalize_text("𝑟𝑟! 𝐴𝐴! Group Computation Model") == "r A Group Computation Model"
    assert _normalize_text("� � �") == ""
    assert _normalize_text("Model�Name") == "Model Name"
    assert (
        _normalize_text("� Important scientific explanation.")
        == "Important scientific explanation."
    )


@pytest.mark.parametrize(
    "text",
    [
        "𝑟𝑟! 𝐴𝐴! = x + y",
        "𝑟𝑟! 𝐴𝐴! ≈ Group Computation Model",
        "𝑟𝑟! 𝐴𝐴! are factorial terms in an equation.",
        "E = mc²",
        "p < 0.05; 95% CI [0.1, 0.2]",
        "Accuracy improves from 72.0% to 84.3% and 86.7% on three datasets.",
        "Figure 4. Group Computation Model and its reward flow.",
        "Table 2. DeepSeekMath-RL 7B accuracy: 72.0%, 84.3%, 86.7%.",
        "x! y! are factorial terms in the expression.",
        "∑ᵢ xᵢ = 1; α² + β² = γ²",
    ],
)
def test_equations_statistics_and_captions_are_preserved(text):
    assert _normalize_text(text) == text


def test_real_pdf_blocks_keep_section_structure_and_captions():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, text in [
            (100, "3.2 Optimizing Group Relative Policy"),
            (160, "An explanatory scientific paragraph."),
            (220, "Figure 4. A meaningful caption."),
            (280, "1. Train a FastText Model"),
        ]:
            page.insert_text((72, y), text)
        parsed = parse_pdf(pdf.tobytes())
    assert "\n\n" in parsed.text
    assert [h.label for h in _headings(parsed.text)] == ["3.2 Optimizing Group Relative Policy"]
    assert "Figure 4. A meaningful caption." in parsed.text
    chunks = chunk_document(parsed)
    assert_text_coverage(parsed, chunks)


async def test_arxiv_defaults_to_relevance_and_keeps_year_bounds():
    def handler(request):
        assert request.url.params["sortBy"] == "relevance"
        assert "submittedDate:[202401010000 TO 202512312359]" in request.url.params["search_query"]
        assert request.url.params["max_results"] == "5"
        return httpx.Response(200, content=ATOM)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert await ArxivClient(http).search("GRPO", 5, year_from=2024, year_to=2025)
