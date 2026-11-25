"""Citation construction and helpers for the research agent (Developer 4).

Conventions (API_CONTRACT A8): answers cite sources as ``[n]`` where ``n`` is ``Citation.ref``.
Snippets are always verbatim substrings of the stored chunk text — never paraphrased.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.integrations.retrieval.base import RetrievedChunk
from app.modules.rag.records import ChunkRecord
from app.schemas.common import Citation

SNIPPET_MAX_CHARS = 280

_WORD = re.compile(r"[a-z0-9]+")
_PROSE_WORD = re.compile(r"[A-Za-z]{2,}")
_SPAN_BREAK = re.compile(r"(?<=[.!?])\s+|\s*\n\s*")
_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how in into
    is it its may might not of on or our over such than that the their them then there these
    they this those to under using via was we were what when where which while who why will
    with without would you your""".split()
)


def query_terms(text: str) -> set[str]:
    return {t for t in _WORD.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def _stem(word: str) -> str:
    # Crude prefix stem so "estimate" matches "estimating"; only used to rank windows.
    return word[:6]


def _spans(text: str) -> list[tuple[int, int]]:
    """Sentence pieces, also broken at line breaks: PDF text interleaves figure labels and
    formula fragments with prose, and line-level pieces let the window skip them."""
    spans, start = [], 0
    for match in _SPAN_BREAK.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _prose_ratio(text: str) -> float:
    """Share of non-space characters that belong to ordinary words (figure debris scores low)."""
    dense = sum(1 for ch in text if not ch.isspace()) or 1
    return sum(len(w) for w in _PROSE_WORD.findall(text)) / dense


def _trim_to_words(text: str, start: int, end: int, max_chars: int) -> tuple[int, int]:
    """Shrink [start, end) to at most max_chars without cutting words when possible."""
    if end - start <= max_chars:
        return start, end
    end = start + max_chars
    space = text.rfind(" ", start, end)
    if space > start + max_chars // 2:
        end = space
    return start, end


def select_snippet(content: str, query: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    """Pick the window of consecutive sentence/line pieces that covers the most query terms.

    Ties prefer a window that starts like a sentence (capital letter), then the one with the
    fewest debris pieces (figure labels / formula fragments: pieces with < 3 words), then the
    most prose, then the earliest.
    """
    if not content.strip():
        return ""
    terms = query_terms(query)
    stems = {_stem(t) for t in terms}
    spans = _spans(content)
    is_debris = [len(_PROSE_WORD.findall(content[a:b])) < 3 for a, b in spans]
    best: tuple[tuple[int, int, int, float, int], int, int] | None = None
    for i, (start, end) in enumerate(spans):
        j = i
        while j + 1 < len(spans) and spans[j + 1][1] - start <= max_chars:
            j += 1
            end = spans[j][1]
        window = content[start:end]
        covered = len(stems & {_stem(w) for w in _WORD.findall(window.lower())})
        key = (
            covered,
            int(content[start].isupper()),
            -sum(is_debris[i : j + 1]),
            _prose_ratio(window),
            -start,
        )
        if best is None or key > best[0]:
            best = (key, start, end)
    assert best is not None
    (covered, *_), start, end = best
    if covered == 0:  # nothing matches: the opening of the chunk is the most neutral excerpt
        start, end = spans[0][0], spans[0][1]
        for _, span_end in spans[1:]:
            if span_end - start > max_chars:
                break
            end = span_end
    if end - start > max_chars:  # a single sentence longer than the budget
        window_start = start
        if covered:
            lowered = content.lower()
            hits = [
                m.start()
                for term in terms
                if (m := re.search(rf"\b{re.escape(term)}", lowered[start:end]))
            ]
            first = start + min(hits) if hits else start
            # Start at a word boundary shortly before the first matching term.
            window_start = max(start, first - max_chars // 4)
            if window_start > start:
                space = content.find(" ", window_start, first + 1)
                window_start = space + 1 if space != -1 else window_start
        start, end = _trim_to_words(content, window_start, end, max_chars)
    return content[start:end].strip()


def build_citation(ref: int, record: ChunkRecord, *, snippet: str, score: float) -> Citation:
    return Citation(
        ref=ref,
        source_type="paper",
        title=record.title,
        paper_id=record.paper_id,
        chunk_id=record.chunk_id,
        arxiv_id=record.arxiv_id,
        doi=record.doi,
        authors=list(record.authors),
        year=record.year,
        url=record.url,
        snippet=snippet,
        score=score,
    )


def _location(metadata: dict) -> str:
    parts = []
    if isinstance(metadata.get("section"), str) and metadata["section"]:
        parts.append(f"§ {metadata['section']}")
    start, end = metadata.get("page_start"), metadata.get("page_end")
    if isinstance(start, int):
        parts.append(f"p. {start}" if end in (None, start) else f"pp. {start}–{end}")
    return ", ".join(parts)


def format_context(
    chunks: Sequence[RetrievedChunk], *, max_chars_per_chunk: int | None = None
) -> str:
    """Numbered evidence block for an LLM prompt; numbers match ``citation.ref``.

    Example line: ``[1] DeepSeekMath (2024) — § 4.1 GRPO, p. 13``
    """
    blocks = []
    for chunk in chunks:
        c = chunk.citation
        head = f"[{c.ref}] {c.title}" + (f" ({c.year})" if c.year else "")
        location = _location(chunk.metadata)
        if location:
            head += f" — {location}"
        text = chunk.content
        if max_chars_per_chunk is not None and len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + " …"
        blocks.append(f"{head}\n{text}")
    return "\n\n".join(blocks)


# Optional leading space is captured so a removed marker does not leave "text ." behind.
_MARKER = re.compile(r"([ \t]?)\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


@dataclass
class FinalizedAnswer:
    answer: str
    citations: list[Citation]
    unknown_refs: list[int] = field(default_factory=list)
    unused_refs: list[int] = field(default_factory=list)


def finalize_citations(answer: str, citations: Sequence[Citation]) -> FinalizedAnswer:
    """Keep only cited sources, renumber them 1..n in order of first use and rewrite markers.

    Markers pointing at unknown refs are removed and reported, so the UI never shows a
    citation that has no source. Markdown links like ``[1](url)`` are left untouched.
    """
    by_ref = {c.ref: c for c in citations}
    mapping: dict[int, int] = {}
    unknown: list[int] = []

    def replace(match: re.Match[str]) -> str:
        new_refs = []
        for raw in match.group(2).split(","):
            ref = int(raw)
            if ref not in by_ref:
                if ref not in unknown:
                    unknown.append(ref)
                continue
            if ref not in mapping:
                mapping[ref] = len(mapping) + 1
            if mapping[ref] not in new_refs:
                new_refs.append(mapping[ref])
        if not new_refs:
            return ""
        return match.group(1) + "[" + ", ".join(str(r) for r in new_refs) + "]"

    rewritten = _MARKER.sub(replace, answer)
    kept = [
        by_ref[old].model_copy(update={"ref": new})
        for old, new in sorted(mapping.items(), key=lambda kv: kv[1])
    ]
    unused = [c.ref for c in citations if c.ref not in mapping]
    return FinalizedAnswer(
        answer=rewritten, citations=kept, unknown_refs=unknown, unused_refs=unused
    )
