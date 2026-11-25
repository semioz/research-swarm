"""Rank fusion and result shaping (pure functions)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TypeVar

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")


def reciprocal_rank_fusion(rankings: Sequence[Sequence[K]], k: int = 60) -> dict[K, float]:
    """RRF: score(d) = sum over lists of 1 / (k + rank), rank starting at 1.

    Returns keys mapped to fused scores; iterate ``sorted(..., key=score, reverse=True)``.
    Duplicate keys inside one list only count at their best rank.
    """
    scores: dict[K, float] = {}
    for ranking in rankings:
        seen: set[K] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def max_rrf_score(num_lists: int, k: int = 60) -> float:
    """Best possible RRF score (rank 1 in every list); used to normalise to 0..1."""
    return num_lists / (k + 1) if num_lists else 1.0


def ranked(scores: dict[K, float]) -> list[K]:
    """Keys by descending score; ties keep insertion order (stable)."""
    return [key for key, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def cap_per_group(items: Iterable[T], group: Callable[[T], Hashable], cap: int | None) -> list[T]:
    """Keep at most ``cap`` items per group, preserving order (diversity across papers)."""
    if cap is None:
        return list(items)
    counts: Counter[Hashable] = Counter()
    kept: list[T] = []
    for item in items:
        key = group(item)
        if counts[key] < cap:
            counts[key] += 1
            kept.append(item)
    return kept
