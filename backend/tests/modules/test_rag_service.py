"""Retrieval orchestration (fusion, reranking, caps, scores, citations) with an in-memory store.

No database and no models: runs in the default SQLite test suite.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

import pytest

from app.core.errors import BadRequestError
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.retrieval.base import RetrievalQuery
from app.modules.rag.filters import RetrievalFilters
from app.modules.rag.records import Candidate, ChunkRecord
from app.modules.rag.service import PgVectorRetrievalService, embedding_text
from tests.conftest import make_settings
from tests.modules.rag_fakes import HashingEmbedder, OverlapReranker, fake_rag_settings

P1, P2 = uuid.uuid4(), uuid.uuid4()


def _record(paper: uuid.UUID, index: int, content: str, section: str | None = None) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=uuid.uuid4(),
        paper_id=paper,
        chunk_index=index,
        content=content,
        metadata={"section": section, "page_start": index + 1, "page_end": index + 1},
        title="Paper one" if paper == P1 else "Paper two",
        year=2024,
        url="https://example.org",
    )


A = _record(P1, 0, "The critic model estimates a value baseline for PPO training.", "Method")
B = _record(P1, 1, "GRPO estimates the baseline from group scores instead of a critic.", "GRPO")
C = _record(P1, 2, "Results on GSM8K improve with reinforcement learning.", "Results")
D = _record(P2, 0, "DPO removes the reward model and optimizes preferences directly.", None)


class FakeStore:
    def __init__(self, vector: Sequence[ChunkRecord], lexical: Sequence[ChunkRecord]) -> None:
        self.records = {r.chunk_id: r for r in (A, B, C, D)}
        self.vector = [Candidate(r.chunk_id, 0.9 - 0.1 * i) for i, r in enumerate(vector)]
        self.lexical = [Candidate(r.chunk_id, 0.5 - 0.1 * i) for i, r in enumerate(lexical)]
        self.calls: list[str] = []
        self.last_filters: RetrievalFilters | None = None

    async def vector_candidates(self, query_vector, *, model, filters, paper_ids, limit):
        self.calls.append("vector")
        self.last_filters = filters
        assert len(query_vector) == 1024 and model == "test-hashing-embedder"
        return self.vector[:limit]

    async def lexical_candidates(self, query, *, filters, paper_ids, limit):
        self.calls.append("lexical")
        return self.lexical[:limit]

    async def load_records(self, chunk_ids):
        return {cid: self.records[cid] for cid in chunk_ids if cid in self.records}

    async def chunks_for_embedding(self, paper_id, chunk_ids):  # pragma: no cover - unused
        raise NotImplementedError

    async def write_embeddings(self, vectors, model):  # pragma: no cover - unused
        raise NotImplementedError


def make_service(store: FakeStore, *, reranker=None, **settings) -> PgVectorRetrievalService:
    app_settings = make_settings("sqlite+aiosqlite://")
    return PgVectorRetrievalService(
        ProviderContext(settings=app_settings, session_factory=None),  # type: ignore[arg-type]
        settings=fake_rag_settings(**settings),
        embedder=HashingEmbedder(),
        reranker=reranker,
        store=store,
    )


QUERY = "How does GRPO estimate the baseline?"


async def test_hybrid_without_reranker_uses_rrf_order_and_normalised_scores():
    store = FakeStore(vector=[A, B, C], lexical=[B, D])
    results = await make_service(store).retrieve(RetrievalQuery(query=QUERY, top_k=5))
    assert [r.chunk_id for r in results] == [B.chunk_id, A.chunk_id, D.chunk_id, C.chunk_id]
    assert results[0].score == pytest.approx(1.0, abs=0.02)  # rank 2 + rank 1 ≈ max
    assert all(0 < r.score <= 1 for r in results)
    assert [r.citation.ref for r in results] == [1, 2, 3, 4]
    meta = results[0].metadata["retrieval"]
    assert meta["vector_rank"] == 2 and meta["lexical_rank"] == 1
    assert meta["reranked"] is False and meta["rerank_score"] is None
    assert store.calls == ["vector", "lexical"] or store.calls == ["lexical", "vector"]


async def test_reranker_decides_final_order_and_score():
    store = FakeStore(vector=[A, C, D], lexical=[C, B])
    reranker = OverlapReranker()
    results = await make_service(store, reranker=reranker).retrieve(
        RetrievalQuery(query=QUERY, top_k=2, filters={"max_per_paper": 5})
    )
    assert results[0].chunk_id == B.chunk_id  # mentions grpo + estimates? + baseline
    assert results[0].metadata["retrieval"]["reranked"] is True
    assert results[0].score == results[0].metadata["retrieval"]["rerank_score"]
    assert results[0].metadata["retrieval"]["reranker_model"] == "test-overlap-reranker"
    assert reranker.calls == [1, 1, 1, 1]  # whole fused pool, one pair per call (batch 1)
    assert len(results) == 2


async def test_rerank_pool_is_bounded_by_candidates_or_top_k():
    reranker = OverlapReranker()
    store = FakeStore(vector=[A, B, C, D], lexical=[])
    await make_service(store, reranker=reranker, rerank_candidates=2).retrieve(
        RetrievalQuery(query=QUERY, top_k=1)
    )
    assert sum(reranker.calls) == 2
    reranker.calls.clear()
    await make_service(store, reranker=reranker, rerank_candidates=2).retrieve(
        RetrievalQuery(query=QUERY, top_k=3)
    )
    assert sum(reranker.calls) == 3


async def test_rerank_falls_back_to_rrf_when_the_time_budget_is_spent():
    class SlowReranker(OverlapReranker):
        def score(self, query, passages):
            import time

            time.sleep(0.05)
            return super().score(query, passages)

    reranker = SlowReranker()
    store = FakeStore(vector=[A, B, C], lexical=[B])
    results = await make_service(
        store, reranker=reranker, rerank_time_budget_seconds=0.01
    ).retrieve(RetrievalQuery(query=QUERY, top_k=3))
    assert sum(reranker.calls) < 3  # stopped early
    assert [r.chunk_id for r in results] == [B.chunk_id, A.chunk_id, C.chunk_id]  # RRF order
    meta = results[0].metadata["retrieval"]
    assert meta["reranked"] is False and meta["rerank_skipped"] == "time_budget"
    assert meta["rerank_score"] is None and meta["reranker_model"] is None
    assert 0 < results[0].score <= 1


async def test_rerank_within_budget_is_not_marked_skipped():
    store = FakeStore(vector=[A, B], lexical=[])
    results = await make_service(store, reranker=OverlapReranker()).retrieve(
        RetrievalQuery(query=QUERY)
    )
    assert results[0].metadata["retrieval"]["rerank_skipped"] is None


async def test_rerank_can_be_switched_off_per_query():
    reranker = OverlapReranker()
    store = FakeStore(vector=[A, B], lexical=[])
    results = await make_service(store, reranker=reranker).retrieve(
        RetrievalQuery(query=QUERY, filters={"rerank": False})
    )
    assert reranker.calls == []
    assert results[0].metadata["retrieval"]["reranked"] is False


async def test_vector_mode_skips_lexical_and_reports_cosine():
    store = FakeStore(vector=[B, A], lexical=[D])
    results = await make_service(store).retrieve(
        RetrievalQuery(query=QUERY, filters={"mode": "vector"})
    )
    assert store.calls == ["vector"]
    assert results[0].score == pytest.approx(0.9)
    assert results[0].metadata["retrieval"]["lexical_rank"] is None


async def test_lexical_mode_never_embeds_the_query():
    store = FakeStore(vector=[A], lexical=[D, B])
    service = make_service(store)
    results = await service.retrieve(RetrievalQuery(query=QUERY, filters={"mode": "lexical"}))
    assert store.calls == ["lexical"]
    assert service.embedder.calls == 0  # type: ignore[attr-defined]
    assert [r.chunk_id for r in results] == [D.chunk_id, B.chunk_id]
    assert results[0].score == pytest.approx(0.5)
    assert results[0].metadata["retrieval"]["embedding_model"] is None


async def test_default_cap_limits_chunks_per_paper():
    store = FakeStore(vector=[A, B, C, D], lexical=[])
    results = await make_service(store, default_max_per_paper=2).retrieve(
        RetrievalQuery(query=QUERY, top_k=10)
    )
    assert [r.paper_id for r in results] == [P1, P1, P2]


async def test_no_default_cap_when_restricted_to_one_paper():
    store = FakeStore(vector=[A, B, C], lexical=[])
    results = await make_service(store, default_max_per_paper=1).retrieve(
        RetrievalQuery(query=QUERY, top_k=10, paper_ids=[P1])
    )
    assert len(results) == 3


async def test_min_score_and_top_k():
    store = FakeStore(vector=[B, A, C, D], lexical=[])
    results = await make_service(store).retrieve(
        RetrievalQuery(query=QUERY, top_k=10, min_score=0.85, filters={"mode": "vector"})
    )
    assert [r.chunk_id for r in results] == [B.chunk_id]


async def test_citations_carry_verbatim_snippets_and_paper_fields():
    store = FakeStore(vector=[B], lexical=[])
    [result] = await make_service(store).retrieve(RetrievalQuery(query=QUERY))
    citation = result.citation
    assert citation.ref == 1 and citation.chunk_id == B.chunk_id and citation.paper_id == P1
    assert citation.snippet and citation.snippet in B.content
    assert citation.year == 2024 and citation.url == "https://example.org"
    assert result.metadata["section"] == "GRPO" and result.metadata["page_start"] == 2


async def test_no_candidates_returns_empty_list():
    store = FakeStore(vector=[], lexical=[])
    assert await make_service(store).retrieve(RetrievalQuery(query=QUERY)) == []


async def test_filters_are_validated_before_any_search():
    store = FakeStore(vector=[A], lexical=[A])
    with pytest.raises(BadRequestError):
        await make_service(store).retrieve(RetrievalQuery(query=QUERY, filters={"nope": 1}))
    assert store.calls == []


async def test_filters_reach_the_store():
    store = FakeStore(vector=[A], lexical=[])
    await make_service(store).retrieve(
        RetrievalQuery(query=QUERY, filters={"year_from": 2020, "categories": ["cs.LG"]})
    )
    assert store.last_filters is not None
    assert store.last_filters.year_from == 2020 and store.last_filters.categories == ("cs.LG",)


async def test_reranker_score_count_mismatch_is_an_integration_error():
    class Broken(OverlapReranker):
        def score(self, query, passages):
            return []

    store = FakeStore(vector=[A, B], lexical=[])
    with pytest.raises(IntegrationError, match="unexpected number"):
        await make_service(store, reranker=Broken()).retrieve(RetrievalQuery(query=QUERY))


def test_embedding_text_layout():
    assert embedding_text("Title", "2. Method", "Body") == "Title\n2. Method\n\nBody"
    assert embedding_text("Title", None, "Body") == "Title\n\nBody"
    assert embedding_text("", None, "Body") == "Body"
