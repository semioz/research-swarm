"""Deterministic stand-ins for the RAG models and a small controlled paper corpus.

Loaded through the same dotted-path mechanism as real providers, e.g.
``retrieval_provider="tests.modules.rag_fakes:FakeModelRetrievalService"``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from datetime import date
from typing import ClassVar

from app.core.errors import NotFoundError
from app.db.base import EMBEDDING_DIM
from app.integrations.base import ProviderContext
from app.integrations.paper_pipeline.base import (
    ChunkData,
    DiscoveredPaper,
    PaperPipelineService,
    PaperReference,
    PaperSearchQuery,
    ProcessedPaper,
)
from app.modules.rag.citations import query_terms
from app.modules.rag.service import PgVectorRetrievalService
from app.modules.rag.settings import RagSettings

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Bag-of-words feature hashing into EMBEDDING_DIM dims, L2-normalised.

    Texts sharing words get a high cosine similarity, which is enough to test ranking,
    filtering and storage without downloading a model.
    """

    model_name = "test-hashing-embedder"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _WORD.findall(text.lower()):
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vector[digest % self.dim] += 1.0 if (digest >> 20) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        if norm == 1.0 and not any(vector):
            vector[0] = 1.0
        return [v / norm for v in vector]


class OverlapReranker:
    """Fraction of query terms present in the passage (a monotone stand-in for a cross-encoder)."""

    model_name = "test-overlap-reranker"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append(len(passages))
        terms = query_terms(query)
        if not terms:
            return [0.0 for _ in passages]
        return [len(terms & set(_WORD.findall(p.lower()))) / len(terms) for p in passages]


def fake_rag_settings(**overrides) -> RagSettings:
    values = {"preload": False, "min_chunk_chars": 40}
    values.update(overrides)
    return RagSettings(_env_file=None, **values)  # type: ignore[call-arg]


class FakeModelRetrievalService(PgVectorRetrievalService):
    """The real provider (real SQL, real fusion) with deterministic fake models."""

    def __init__(self, context: ProviderContext) -> None:
        super().__init__(
            context,
            settings=fake_rag_settings(),
            embedder=HashingEmbedder(),
            reranker=OverlapReranker(),
        )


# --- Controlled corpus -------------------------------------------------------------------------

CORPUS: dict[str, dict] = {
    "2402.03300": {
        "title": "DeepSeekMath: Pushing the Limits of Mathematical Reasoning",
        "date": date(2024, 2, 5),
        "categories": ["cs.CL", "cs.LG"],
        "chunks": [
            (
                "1. Introduction",
                1,
                "DeepSeekMath is a domain-specific language model pre-trained "
                "on a large math corpus collected from Common Crawl with a fastText classifier.",
            ),
            (
                "4.1. Group Relative Policy Optimization",
                13,
                "GRPO foregoes the critic model, "
                "instead estimating the baseline from group scores of sampled outputs, which "
                "significantly reduces training resources compared with PPO.",
            ),
            ("4.1. Group Relative Policy Optimization", 13, "4.1 GRPO"),  # tiny heading chunk
            (
                "5. Results",
                15,
                "Reinforcement learning with GRPO improves accuracy on GSM8K and "
                "MATH benchmarks for the instruction-tuned model.",
            ),
        ],
    },
    "1707.06347": {
        "title": "Proximal Policy Optimization Algorithms",
        "date": date(2017, 7, 20),
        "categories": ["cs.LG"],
        "chunks": [
            (
                "3. Clipped Surrogate Objective",
                3,
                "PPO uses a clipped surrogate objective that "
                "removes the incentive for moving the probability ratio outside a trust region.",
            ),
            (
                "4. Value Function",
                4,
                "A learned state value function is used as the baseline "
                "by the critic to reduce the variance of the advantage estimate.",
            ),
        ],
    },
    "2305.18290": {
        "title": "Direct Preference Optimization",
        "date": date(2023, 5, 29),
        "categories": ["cs.LG", "cs.AI"],
        "chunks": [
            (
                "2. Preliminaries",
                2,
                "The Bradley-Terry model expresses human preference "
                "probabilities through a latent reward function.",
            ),
            (
                "4. Direct Preference Optimization",
                4,
                "DPO optimizes the policy directly from "
                "preference data without fitting an explicit reward model or using reinforcement "
                "learning.",
            ),
        ],
    },
}


class CorpusPipeline(PaperPipelineService):
    """Paper pipeline serving CORPUS; titles are real-looking so citations can be checked."""

    provider_name: ClassVar[str] = "test-corpus"

    async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]:
        return []

    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        entry = CORPUS.get(ref.arxiv_id or "")
        if entry is None:
            raise NotFoundError("Paper not found in test corpus")
        paper = DiscoveredPaper(
            title=entry["title"],
            authors=["Test Author"],
            publication_date=entry["date"],
            arxiv_id=ref.arxiv_id,
            source_url=f"https://arxiv.org/abs/{ref.arxiv_id}",
            source="arxiv",
            metadata={"categories": entry["categories"]},
        )
        chunks = [
            ChunkData(
                chunk_index=i,
                content=content,
                metadata={"section": section, "page": page, "page_start": page, "page_end": page},
            )
            for i, (section, page, content) in enumerate(entry["chunks"])
        ]
        return ProcessedPaper(paper=paper, chunks=chunks)
