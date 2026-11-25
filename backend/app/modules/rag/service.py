"""Developer 3 provider: ``PgVectorRetrievalService``.

* ``index_chunks``: embeds already-persisted chunks with bge-m3 and writes
  ``paper_chunks.embedding`` / ``embedding_model``.
* ``retrieve``: hybrid search (pgvector HNSW + Postgres FTS) fused with RRF, reranked by a
  cross-encoder, returned with citations.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

from app.db.base import EMBEDDING_DIM
from app.integrations.base import IntegrationError, ProviderContext
from app.integrations.retrieval.base import (
    IndexRequest,
    IndexResult,
    RetrievalQuery,
    RetrievalService,
    RetrievedChunk,
)
from app.modules.rag.citations import build_citation, select_snippet
from app.modules.rag.filters import parse_filters
from app.modules.rag.fusion import cap_per_group, max_rrf_score, ranked, reciprocal_rank_fusion
from app.modules.rag.models import (
    CrossEncoderReranker,
    Embedder,
    Reranker,
    SentenceTransformerEmbedder,
)
from app.modules.rag.records import Candidate, ChunkRecord
from app.modules.rag.settings import RagSettings
from app.modules.rag.store import ChunkStore, PostgresChunkStore

logger = logging.getLogger(__name__)
R = TypeVar("R")
_DEFAULT: Any = object()


def embedding_text(title: str, section: str | None, content: str) -> str:
    """Text actually embedded for a chunk: paper title and section give the vector context."""
    head = "\n".join(part for part in (title.strip(), (section or "").strip()) if part)
    return f"{head}\n\n{content}" if head else content


class PgVectorRetrievalService(RetrievalService):
    provider_name: ClassVar[str] = "pgvector"

    def __init__(
        self,
        context: ProviderContext,
        *,
        settings: RagSettings | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = _DEFAULT,
        store: ChunkStore | None = None,
    ) -> None:
        super().__init__(context)
        self.settings = settings or RagSettings()
        s = self.settings
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            s.embedding_model,
            device=s.device,
            cache_dir=s.cache_dir,
            max_seq_length=s.embedding_max_seq_length,
            batch_size=s.embed_batch_size,
        )
        if reranker is _DEFAULT:
            reranker = (
                CrossEncoderReranker(
                    s.reranker_model,
                    device=s.device,
                    cache_dir=s.cache_dir,
                    max_length=s.reranker_max_length,
                    batch_size=s.rerank_batch_size,
                )
                if s.reranker_enabled
                else None
            )
        self.reranker: Reranker | None = reranker
        self.store: ChunkStore = store or PostgresChunkStore(
            context.session_factory, ef_search=s.hnsw_ef_search, min_chunk_chars=s.min_chunk_chars
        )
        # CPU inference is not parallelisable in a useful way; bound it.
        self._inference = asyncio.Semaphore(s.max_concurrent_inference)
        if s.preload:
            for model in (self.embedder, self.reranker):
                preload = getattr(model, "preload", None)
                if callable(preload):
                    preload()

    async def _infer(self, fn: Callable[..., R], *args: Any) -> R:
        async with self._inference:
            return await asyncio.to_thread(fn, *args)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = await self._infer(self.embedder.embed, texts)
        if len(vectors) != len(texts):
            raise IntegrationError("Embedding model returned an unexpected number of vectors")
        for vector in vectors:
            if len(vector) != EMBEDDING_DIM:
                raise IntegrationError(
                    f"Embedding model produced {len(vector)}-dim vectors; the database expects "
                    f"{EMBEDDING_DIM} (check RAG_EMBEDDING_MODEL)"
                )
        return vectors

    async def _rerank(
        self, query: str, pool: list[ChunkRecord], deadline: float
    ) -> list[float] | None:
        """Score the pool in small slices; give up (None) once the time budget is spent.

        Slices run best-RRF-first, and the deadline is checked before each one, so a slow CPU
        or a queue of concurrent queries degrades to the RRF order instead of a 504.
        """
        assert self.reranker is not None
        passages = [embedding_text(r.title, r.section, r.content) for r in pool]
        step = self.settings.rerank_batch_size
        scores: list[float] = []
        for start in range(0, len(passages), step):
            if time.monotonic() > deadline:
                logger.warning(
                    "Rerank time budget (%.0f s) exhausted after %d/%d passages; "
                    "returning the fused order",
                    self.settings.rerank_time_budget_seconds,
                    len(scores),
                    len(passages),
                )
                return None
            part = passages[start : start + step]
            part_scores = await self._infer(self.reranker.score, query, part)
            if len(part_scores) != len(part):
                raise IntegrationError("Reranker returned an unexpected number of scores")
            scores.extend(float(s) for s in part_scores)
        return scores

    # --- indexing -----------------------------------------------------------------------------

    async def index_chunks(self, request: IndexRequest) -> IndexResult:
        model = self.embedder.model_name
        if not request.chunks:
            return IndexResult(paper_id=request.paper_id, indexed_count=0, embedding_model=model)
        title, chunks = await self.store.chunks_for_embedding(
            request.paper_id, [c.chunk_id for c in request.chunks]
        )
        vectors = await self._embed([embedding_text(title, c.section, c.content) for c in chunks])
        written = await self.store.write_embeddings(
            [(c.chunk_id, v) for c, v in zip(chunks, vectors, strict=True)], model
        )
        logger.info("Indexed %d chunk(s) of paper %s with %s", written, request.paper_id, model)
        return IndexResult(paper_id=request.paper_id, indexed_count=written, embedding_model=model)

    # --- retrieval ----------------------------------------------------------------------------

    async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        s = self.settings
        deadline = time.monotonic() + s.rerank_time_budget_seconds
        filters = parse_filters(query.filters)
        paper_ids = list(dict.fromkeys(query.paper_ids)) if query.paper_ids else None
        use_rerank = self.reranker is not None and filters.rerank is not False
        rerank_skipped: str | None = None

        async def vector_side() -> list[Candidate]:
            if not filters.uses_vectors:
                return []
            [query_vector] = await self._embed([query.query])
            return await self.store.vector_candidates(
                query_vector,
                model=self.embedder.model_name,
                filters=filters,
                paper_ids=paper_ids,
                limit=s.vector_candidates,
            )

        async def lexical_side() -> list[Candidate]:
            if not filters.uses_lexical:
                return []
            return await self.store.lexical_candidates(
                query.query, filters=filters, paper_ids=paper_ids, limit=s.lexical_candidates
            )

        vector, lexical = await asyncio.gather(vector_side(), lexical_side())
        rankings = [[c.chunk_id for c in side] for side in (vector, lexical) if side]
        fused = reciprocal_rank_fusion(rankings, k=s.rrf_k)
        if not fused:
            return []

        vector_info = {c.chunk_id: (rank, c.score) for rank, c in enumerate(vector, 1)}
        lexical_info = {c.chunk_id: (rank, c.score) for rank, c in enumerate(lexical, 1)}
        # Cross-encoder cost grows linearly with the pool, so it is bounded more tightly than
        # the cheap RRF-only pool (which leaves room for the per-paper cap).
        pool_size = (
            max(s.rerank_candidates, query.top_k)
            if use_rerank
            else max(s.rerank_candidates, query.top_k * 3)
        )
        pool_ids = ranked(fused)[:pool_size]
        records = await self.store.load_records(pool_ids)
        pool = [records[cid] for cid in pool_ids if cid in records]

        rerank_scores: dict[Any, float] = {}
        if use_rerank and pool:
            scores = await self._rerank(query.query, pool, deadline)
            if scores is None:
                use_rerank, rerank_skipped = False, "time_budget"
            else:
                rerank_scores = {r.chunk_id: score for r, score in zip(pool, scores, strict=True)}
                pool.sort(key=lambda r: rerank_scores[r.chunk_id], reverse=True)

        def final_score(record: ChunkRecord) -> float:
            if use_rerank:
                return rerank_scores[record.chunk_id]
            if filters.mode == "vector":
                return vector_info[record.chunk_id][1]
            if filters.mode == "lexical":
                return lexical_info[record.chunk_id][1]
            return fused[record.chunk_id] / max_rrf_score(len(rankings), s.rrf_k)

        # Diversity across papers, unless the caller asked about exactly one paper.
        cap = filters.max_per_paper
        if cap is None and not (paper_ids and len(paper_ids) == 1):
            cap = s.default_max_per_paper
        selected = cap_per_group(pool, lambda r: r.paper_id, cap)
        if query.min_score is not None:
            selected = [r for r in selected if final_score(r) >= query.min_score]
        selected = selected[: query.top_k]

        results = []
        for ref, record in enumerate(selected, start=1):
            score = round(final_score(record), 6)
            v_rank, v_sim = vector_info.get(record.chunk_id, (None, None))
            l_rank, l_score = lexical_info.get(record.chunk_id, (None, None))
            retrieval_meta = {
                "mode": filters.mode,
                "reranked": use_rerank,
                "rerank_skipped": rerank_skipped,
                "vector_rank": v_rank,
                "vector_similarity": round(v_sim, 6) if v_sim is not None else None,
                "lexical_rank": l_rank,
                "lexical_rank_score": round(l_score, 6) if l_score is not None else None,
                "rrf_score": round(fused[record.chunk_id], 6),
                "rerank_score": round(rerank_scores[record.chunk_id], 6) if use_rerank else None,
                "embedding_model": self.embedder.model_name if v_rank else None,
                "reranker_model": self.reranker.model_name
                if use_rerank and self.reranker
                else None,
            }
            results.append(
                RetrievedChunk(
                    chunk_id=record.chunk_id,
                    paper_id=record.paper_id,
                    chunk_index=record.chunk_index,
                    content=record.content,
                    score=score,
                    metadata={**record.metadata, "retrieval": retrieval_meta},
                    citation=build_citation(
                        ref,
                        record,
                        snippet=select_snippet(record.content, query.query),
                        score=score,
                    ),
                )
            )
        return results
