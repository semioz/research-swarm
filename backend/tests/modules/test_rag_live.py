"""Opt-in checks with the real models (downloads ≈4.5 GB on first run).

RUN_RAG_LIVE=1 python -m pytest -q tests/modules/test_rag_live.py
"""

from __future__ import annotations

import math
import os

import pytest

from app.db.base import EMBEDDING_DIM
from app.modules.rag.models import CrossEncoderReranker, SentenceTransformerEmbedder
from app.modules.rag.settings import RagSettings

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_RAG_LIVE") != "1", reason="Set RUN_RAG_LIVE=1 to load the real models"
)

QUERY = "How does GRPO estimate the baseline without a critic?"
RELEVANT = (
    "GRPO foregoes the critic model, instead estimating the baseline from group scores, "
    "significantly reducing training resources."
)
NEAR_MISS = (
    "PPO trains a value function alongside the policy; the critic provides the baseline for "
    "advantage estimation."
)
IRRELEVANT = "The corpus was deduplicated and filtered with a fastText classifier."


@pytest.fixture(scope="module")
def settings() -> RagSettings:
    return RagSettings(_env_file=None)


@pytest.fixture(scope="module")
def embedder(settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        device=settings.device,
        cache_dir=settings.cache_dir,
        max_seq_length=settings.embedding_max_seq_length,
    )


@pytest.fixture(scope="module")
def reranker(settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(
        settings.reranker_model,
        device=settings.device,
        cache_dir=settings.cache_dir,
        max_length=settings.reranker_max_length,
    )


def _cos(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_embedder_matches_the_database_dimension(embedder):
    assert embedder.dimension == EMBEDDING_DIM
    [vector] = embedder.embed([RELEVANT])
    assert len(vector) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-4)


def test_embedder_ranks_the_answer_first(embedder):
    q, relevant, irrelevant = embedder.embed([QUERY, RELEVANT, IRRELEVANT])
    assert _cos(q, relevant) > _cos(q, irrelevant) + 0.1


def test_reranker_separates_answer_from_near_miss(reranker):
    relevant, near_miss, irrelevant = reranker.score(QUERY, [RELEVANT, NEAR_MISS, IRRELEVANT])
    assert all(0.0 <= s <= 1.0 for s in (relevant, near_miss, irrelevant))
    assert relevant > near_miss > irrelevant
