"""Pure unit tests for the RAG module (no database, no models)."""

from __future__ import annotations

import uuid

import pytest

from app.core.errors import BadRequestError
from app.integrations.base import IntegrationError
from app.integrations.retrieval.base import RetrievedChunk
from app.modules.rag.citations import (
    build_citation,
    finalize_citations,
    format_context,
    query_terms,
    select_snippet,
)
from app.modules.rag.eval import (
    DEFAULT_GOLDEN,
    ConfigResult,
    first_relevant_rank,
    format_report,
    load_golden,
)
from app.modules.rag.filters import RetrievalFilters, parse_filters
from app.modules.rag.fusion import cap_per_group, max_rrf_score, ranked, reciprocal_rank_fusion
from app.modules.rag.models import _LazyModel
from app.modules.rag.records import ChunkRecord
from app.modules.rag.settings import RagSettings
from app.schemas.common import Citation

# --- filters -------------------------------------------------------------------------------------


def test_filters_default_to_hybrid():
    assert parse_filters({}) == RetrievalFilters()
    assert parse_filters(None).mode == "hybrid"


def test_filters_parse_all_supported_keys():
    f = parse_filters(
        {
            "mode": "vector",
            "rerank": False,
            "year_from": 2023,
            "year_to": 2025,
            "sources": ["arxiv", "arxiv"],
            "categories": ["cs.LG"],
            "sections": [" Method "],
            "max_per_paper": 2,
        }
    )
    assert f.mode == "vector" and f.rerank is False
    assert (f.year_from, f.year_to) == (2023, 2025)
    assert f.sources == ("arxiv",)  # deduplicated
    assert f.sections == ("Method",)  # stripped
    assert f.max_per_paper == 2
    assert f.uses_vectors and not f.uses_lexical


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"mode": "semantic"},
        {"rerank": "yes"},
        {"year_from": "2024"},
        {"year_from": True},
        {"max_per_paper": 0},
        {"sources": ["web"]},
        {"sections": [""]},
        {"year_from": 2025, "year_to": 2020},
    ],
)
def test_invalid_filters_raise_bad_request(raw):
    with pytest.raises(BadRequestError) as exc:
        parse_filters(raw)
    assert exc.value.code == "INVALID_FILTERS"
    assert exc.value.status_code == 400


def test_invalid_filter_details_do_not_echo_input():
    with pytest.raises(BadRequestError) as exc:
        parse_filters({"categories": ["x" * 500]})
    assert "x" * 50 not in str(exc.value.details)


# --- fusion --------------------------------------------------------------------------------------


def test_rrf_rewards_agreement_between_lists():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)
    assert ranked(scores)[0] == "b"
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert set(scores) == {"a", "b", "c", "d"}


def test_rrf_counts_duplicates_once_per_list():
    scores = reciprocal_rank_fusion([["a", "a", "b"]], k=1)
    assert scores["a"] == pytest.approx(1 / 2)
    assert scores["b"] == pytest.approx(1 / 4)


def test_max_rrf_score_normalises_to_one():
    scores = reciprocal_rank_fusion([["a"], ["a"]], k=60)
    assert scores["a"] / max_rrf_score(2, 60) == pytest.approx(1.0)


def test_cap_per_group_preserves_order():
    items = [("p1", 1), ("p1", 2), ("p2", 3), ("p1", 4), ("p2", 5)]
    assert cap_per_group(items, lambda i: i[0], 1) == [("p1", 1), ("p2", 3)]
    assert cap_per_group(items, lambda i: i[0], None) == items


# --- snippets ----------------------------------------------------------------------------------


TEXT = (
    "Large language models are trained on web data. "
    "GRPO foregoes the critic model, instead estimating the baseline from group scores. "
    "This significantly reduces training resources. "
    "The results are reported in Table 3."
)


def test_query_terms_drop_stopwords_and_short_tokens():
    assert query_terms("How does GRPO estimate the baseline?") == {"grpo", "estimate", "baseline"}


def test_snippet_picks_the_most_relevant_sentence_window():
    snippet = select_snippet(TEXT, "How does GRPO estimate the baseline?", max_chars=120)
    assert snippet.startswith("GRPO foregoes the critic model")
    assert snippet in TEXT  # verbatim
    assert len(snippet) <= 120


def test_snippet_without_matches_starts_at_beginning():
    snippet = select_snippet(TEXT, "quantum chromodynamics", max_chars=60)
    assert TEXT.startswith(snippet)
    assert len(snippet) <= 60


def test_snippet_of_one_long_sentence_is_centred_on_the_match():
    text = "word " * 200 + "the baseline is estimated from group scores " + "tail " * 100
    snippet = select_snippet(text.strip(), "baseline group", max_chars=100)
    assert "baseline" in snippet
    assert len(snippet) <= 100
    assert snippet in text


def test_snippet_handles_empty_content():
    assert select_snippet("", "anything") == ""
    assert select_snippet("  \n ", "anything") == ""


def test_snippet_skips_figure_debris_before_the_answer():
    # Real PDF text (DeepSeekMath p.12): figure labels glued to the answering sentence.
    content = (
        '𝑟𝑟!\n𝐴𝐴!\nGroup\nComputation\nModel\nPolicy\nModel\n…\n𝑜𝑜"\n𝑞𝑞\n'
        "Figure 4 | Demonstration of PPO and our GRPO. GRPO foregoes the value model, instead\n"
        "estimating the baseline from group scores, significantly reducing training resources."
    )
    snippet = select_snippet(content, "How does GRPO estimate the baseline?", max_chars=280)
    assert snippet in content
    assert snippet.startswith("GRPO foregoes the value model")  # not "Group\nComputation\n..."
    assert "GRPO foregoes the value model" in snippet
    assert "baseline from group scores" in snippet


def test_snippet_matches_inflected_query_terms():
    content = "Unrelated opening sentence here. The estimating procedure is described below."
    assert select_snippet(content, "estimate", max_chars=50).startswith("The estimating")


# --- citations -----------------------------------------------------------------------------------


def _record(**overrides) -> ChunkRecord:
    values = dict(
        chunk_id=uuid.uuid4(),
        paper_id=uuid.uuid4(),
        chunk_index=7,
        content=TEXT,
        metadata={"section": "4.1 GRPO", "page_start": 13, "page_end": 14},
        title="DeepSeekMath",
        authors=["Zhihong Shao"],
        arxiv_id="2402.03300",
        url="https://arxiv.org/abs/2402.03300",
        year=2024,
    )
    values.update(overrides)
    return ChunkRecord(**values)


def test_build_citation_copies_paper_fields():
    record = _record()
    citation = build_citation(1, record, snippet="GRPO foregoes", score=0.9)
    assert citation.ref == 1 and citation.source_type == "paper"
    assert citation.paper_id == record.paper_id and citation.chunk_id == record.chunk_id
    assert citation.arxiv_id == "2402.03300" and citation.year == 2024
    assert citation.snippet == "GRPO foregoes"


def _retrieved(ref: int, record: ChunkRecord) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=record.chunk_id,
        paper_id=record.paper_id,
        chunk_index=record.chunk_index,
        content=record.content,
        score=0.5,
        metadata=record.metadata,
        citation=build_citation(ref, record, snippet="s", score=0.5),
    )


def test_format_context_numbers_match_refs_and_include_location():
    context = format_context(
        [_retrieved(1, _record()), _retrieved(2, _record(title="Other", year=None, metadata={}))],
        max_chars_per_chunk=30,
    )
    assert context.startswith("[1] DeepSeekMath (2024) — § 4.1 GRPO, pp. 13–14\n")
    assert "\n\n[2] Other\n" in context
    assert " …" in context


def _citation(ref: int, title: str) -> Citation:
    return Citation(ref=ref, title=title)


def test_finalize_citations_renumbers_in_order_of_use():
    cites = [_citation(1, "A"), _citation(2, "B"), _citation(3, "C")]
    result = finalize_citations("C says x [3]. A agrees [1, 3]. Link [2](http://x).", cites)
    assert result.answer == "C says x [1]. A agrees [2, 1]. Link [2](http://x)."
    assert [(c.ref, c.title) for c in result.citations] == [(1, "C"), (2, "A")]
    assert result.unused_refs == [2]
    assert result.unknown_refs == []


def test_finalize_citations_removes_unknown_markers():
    result = finalize_citations("Claim [9]. Other [1][9].", [_citation(1, "A")])
    assert result.answer == "Claim. Other [1]."
    assert result.unknown_refs == [9]
    assert [c.ref for c in result.citations] == [1]


# --- settings / models ---------------------------------------------------------------------------


def test_settings_defaults_and_reranker_toggle(monkeypatch):
    monkeypatch.delenv("RAG_RERANKER_MODEL", raising=False)
    settings = RagSettings(_env_file=None)
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.reranker_enabled
    assert not RagSettings(_env_file=None, reranker_model="none").reranker_enabled


def test_rerank_budget_leaves_headroom_under_the_backend_timeout(monkeypatch):
    # A pair can start right before the budget expires and take ~2 s on CPU; the backend
    # cancels retrieve() at INTEGRATION_TIMEOUT_SECONDS, which would turn the result into a 504.
    from app.core.config import Settings

    for name in ("RAG_RERANK_TIME_BUDGET_SECONDS", "INTEGRATION_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    budget = RagSettings(_env_file=None).rerank_time_budget_seconds
    timeout = Settings(_env_file=None).integration_timeout_seconds
    assert (budget, timeout) == (60.0, 75.0)
    assert timeout - budget >= 15


def test_settings_read_rag_prefixed_env(monkeypatch):
    monkeypatch.setenv("RAG_VECTOR_CANDIDATES", "77")
    assert RagSettings(_env_file=None).vector_candidates == 77


def test_eval_metrics():
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    assert first_relevant_rank([a, b, c], {b, c}) == 2
    assert first_relevant_rank([a], {b}) is None
    result = ConfigResult("hybrid", ranks=[1, 3, None, 6], latencies=[1.0, 3.0])
    assert result.recall_at(1) == 0.25
    assert result.recall_at(5) == 0.5
    assert result.mrr == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)
    assert result.mean_latency == 2.0
    report = format_report([result], ["unanswered question"])
    assert "hybrid" in report and "0.25" in report and "unanswered question" in report


def test_default_golden_set_is_valid():
    golden = load_golden(DEFAULT_GOLDEN)
    assert len(golden) >= 10
    assert all(item.query and item.arxiv_id and item.contains for item in golden)
    assert len({item.query for item in golden}) == len(golden)


def test_lazy_model_loads_once_and_wraps_errors():
    calls = []

    def loader():
        calls.append(1)
        return object()

    lazy = _LazyModel("thing", loader)
    assert lazy.get() is lazy.get()
    assert len(calls) == 1

    def broken():
        raise OSError("disk full at /secret/path")

    failing = _LazyModel("broken thing", broken)
    with pytest.raises(IntegrationError) as exc:
        failing.get()
    assert exc.value.message == "Could not load broken thing"
