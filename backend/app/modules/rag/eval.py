"""Retrieval quality evaluation on a small golden set.

Each golden item names a question and the paper/text that answers it. A chunk is relevant when
it belongs to that paper and contains every ``contains`` phrase (case-insensitive). Every
configuration is run on the same questions and reported as Recall@1/@5, MRR@10 and latency.

    python -m app.modules.rag.eval                       # default golden set, all configs
    python -m app.modules.rag.eval --golden my.json --configs hybrid,hybrid+rerank
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.db.session import SessionFactory
from app.integrations.retrieval.base import RetrievalQuery, RetrievalService
from app.models import Paper, PaperChunk

DEFAULT_GOLDEN = Path(__file__).with_name("eval_golden.json")
CONFIGS: dict[str, dict[str, Any]] = {
    "vector": {"mode": "vector", "rerank": False},
    "lexical": {"mode": "lexical", "rerank": False},
    "hybrid": {"mode": "hybrid", "rerank": False},
    "hybrid+rerank": {"mode": "hybrid", "rerank": True},
}
K = 10


@dataclass(frozen=True)
class GoldenItem:
    query: str
    arxiv_id: str
    contains: tuple[str, ...]


@dataclass
class ConfigResult:
    name: str
    ranks: list[int | None] = field(default_factory=list)  # 1-based rank of first relevant hit
    latencies: list[float] = field(default_factory=list)

    def recall_at(self, k: int) -> float:
        return sum(1 for r in self.ranks if r is not None and r <= k) / max(len(self.ranks), 1)

    @property
    def mrr(self) -> float:
        return sum(1 / r for r in self.ranks if r is not None) / max(len(self.ranks), 1)

    @property
    def mean_latency(self) -> float:
        return sum(self.latencies) / max(len(self.latencies), 1)


def load_golden(path: Path) -> list[GoldenItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenItem(query=i["query"], arxiv_id=i["arxiv_id"], contains=tuple(i["contains"]))
        for i in data["items"]
    ]


def first_relevant_rank(result_ids: Sequence[uuid.UUID], relevant: set[uuid.UUID]) -> int | None:
    for rank, chunk_id in enumerate(result_ids, start=1):
        if chunk_id in relevant:
            return rank
    return None


async def relevant_chunks(
    session_factory: SessionFactory, item: GoldenItem
) -> tuple[uuid.UUID | None, set[uuid.UUID]]:
    async with session_factory() as db:
        paper_id = await db.scalar(select(Paper.id).where(Paper.arxiv_id == item.arxiv_id))
        if paper_id is None:
            return None, set()
        rows = (
            await db.execute(
                select(PaperChunk.id, PaperChunk.content).where(PaperChunk.paper_id == paper_id)
            )
        ).all()
    phrases = [p.lower() for p in item.contains]
    return paper_id, {cid for cid, content in rows if all(p in content.lower() for p in phrases)}


async def evaluate(
    service: RetrievalService,
    session_factory: SessionFactory,
    golden: Sequence[GoldenItem],
    configs: Sequence[str],
    *,
    restrict_to_paper: bool = False,
) -> tuple[list[ConfigResult], list[str]]:
    """Returns per-config results and the questions skipped (paper or answer text missing)."""
    results = [ConfigResult(name) for name in configs]
    skipped: list[str] = []
    for item in golden:
        paper_id, relevant = await relevant_chunks(session_factory, item)
        if not relevant:
            skipped.append(item.query)
            continue
        for result in results:
            query = RetrievalQuery(
                query=item.query,
                top_k=K,
                paper_ids=[paper_id] if restrict_to_paper and paper_id else None,
                filters={**CONFIGS[result.name], "max_per_paper": K},
            )
            started = time.perf_counter()
            hits = await service.retrieve(query)
            result.latencies.append(time.perf_counter() - started)
            result.ranks.append(first_relevant_rank([h.chunk_id for h in hits], relevant))
    return results, skipped


def format_report(results: Sequence[ConfigResult], skipped: Sequence[str]) -> str:
    lines = [
        f"{'config':<15}{'n':>4}{'R@1':>8}{'R@5':>8}{'MRR@10':>9}{'latency s':>11}",
        "-" * 55,
    ]
    for r in results:
        lines.append(
            f"{r.name:<15}{len(r.ranks):>4}{r.recall_at(1):>8.2f}{r.recall_at(5):>8.2f}"
            f"{r.mrr:>9.3f}{r.mean_latency:>11.2f}"
        )
    if skipped:
        lines.append(f"\nskipped {len(skipped)} question(s) without an ingested answer:")
        lines += [f"  - {q}" for q in skipped]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--per-paper", action="store_true", help="restrict search to the paper")
    parser.add_argument("--details", action="store_true", help="print the rank per question")
    args = parser.parse_args(argv)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        parser.error(f"unknown config(s) {unknown}; choose from {list(CONFIGS)}")
    golden = load_golden(args.golden)

    from app.modules.rag.cli import run_with_service

    async def run(service, session_factory):
        return await evaluate(
            service, session_factory, golden, configs, restrict_to_paper=args.per_paper
        )

    results, skipped = run_with_service(run)
    print(format_report(results, skipped))
    if args.details:
        answered = [g for g in golden if g.query not in skipped]
        for index, item in enumerate(answered):
            ranks = "  ".join(f"{r.name}={r.ranks[index] or '-'}" for r in results)
            print(f"{ranks}  | {item.query}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
