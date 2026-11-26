"""Context-aware scientific sections and bounded chunks with cleaned-text offsets.

Default 800/100 counts Unicode lexical tokens, not embedding-model tokens.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass

from app.integrations.paper_pipeline.base import ChunkData
from app.modules.pipeline.pdf_parser import ParsedPDF

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.)\s+(.+)$")
KNOWN_TITLE = re.compile(
    r"abstract|introduction|background|related work|methods?|methodology|"
    r"training|evaluation|architecture|analysis|approach|optimization|preliminaries|"
    r"implementation|ablations?|ablation studies|datasets?|experimental setup|"
    r"experiments?(?: and results)?|results?(?: and discussion)?|"
    r"discussion|conclusions?|limitations|references|bibliography|"
    r"acknowledg(?:e)?ments|appendi(?:x|ces)(?:\s+[A-Z](?:[.:])?)?(?:\s+.{1,70})?",
    re.I,
)
LIST_ACTION = re.compile(
    r"^(?:train|run|use|load|download|install|create|select|repeat|set|compute|"
    r"evaluate|initialize|return|choose|update|add|remove|click)\s+",
    re.I,
)
AUTHOR_INITIAL = re.compile(r"\b[A-Z]\.\s*[A-Z][a-z]+")


@dataclass(frozen=True)
class ChunkConfig:
    size: int = 800
    overlap: int = 100

    def __post_init__(self) -> None:
        if self.size < 2 or not 0 <= self.overlap < self.size:
            raise ValueError("Chunk size must be >= 2 and overlap must be >= 0 and < size")


@dataclass(frozen=True)
class _Heading:
    start: int
    end: int
    label: str


def _headings(text: str) -> list[_Heading]:
    """Recognize standalone titles, not citation entries or procedural list steps."""
    lines = text.splitlines(keepends=True)
    found = []
    offset = 0
    references = False
    for index, line in enumerate(lines):
        label = line.strip()
        start = offset + len(line) - len(line.lstrip())
        offset += len(line)
        if not label or len(label) > 100:
            continue
        numbered = NUMBERED.fullmatch(label)
        title = numbered[2] if numbered else label
        title = title.rstrip(":").strip()
        appendix = bool(re.match(r"appendi(?:x|ces)\b", title, re.I))
        if references and not appendix:
            continue
        known = bool(KNOWN_TITLE.fullmatch(title))
        author_list = len(AUTHOR_INITIAL.findall(label)) >= 2 or bool(
            re.fullmatch(r"(?:[A-Z]\.\s*)+[A-Z][a-z]+", title)
        )
        if (
            re.match(r"(?:19|20)\d{2}\b", label)
            or re.search(r"\b(?:ISBN|ISSN)(?:-\d{2})?\s*:?\s*\d", label, re.I)
            or author_list
            or LIST_ACTION.match(title)
        ):
            continue
        if not known:
            # Unknown numbered titles need block separation and title-like structure.
            # PDF extraction preserves blank lines between blocks for this purpose.
            before = index == 0 or not lines[index - 1].strip()
            after = index + 1 == len(lines) or not lines[index + 1].strip()
            words = title.split()
            if (
                not numbered
                or not before
                or not after
                or not 2 <= len(words) <= 12
                or not title[0].isupper()
                or re.search(r"[.!?;]$", title)
                or re.search(r"https?://|\bdoi\b", title, re.I)
            ):
                continue
            # Adjacent numbered lines are usually a list rather than scientific sections.
            neighbours = [lines[i].strip() for i in (index - 2, index + 2) if 0 <= i < len(lines)]
            if any(NUMBERED.fullmatch(item) for item in neighbours):
                continue
        found.append(_Heading(start, start + len(label), label))
        references = title.casefold() in {"references", "bibliography"}
    return found


def _section_spans(text: str, starts: list[int]) -> list[tuple[int, int, int, str | None]]:
    """Token start, token end, body start (after heading), label."""
    headings = _headings(text)
    spans = []
    left, body_start, label = 0, 0, None
    for heading in headings:
        boundary = bisect_left(starts, heading.start)
        if boundary > left:
            spans.append((left, boundary, body_start, label))
        left = boundary
        body_start = bisect_left(starts, heading.end)
        label = heading.label
    if left < len(starts):
        spans.append((left, len(starts), body_start, label))
    return spans


def _groups(spans: list[tuple[int, int, int, str | None]], minimum: int) -> list[tuple[int, int]]:
    groups = [(left, right) for left, right, _, _ in spans]
    index = 0
    while index < len(groups):
        left, right = groups[index]
        heading_only = all(
            body >= end for start, end, body, _ in spans if start < right and end > left
        )
        if right - left >= minimum and not heading_only:
            index += 1
        elif index + 1 < len(groups):
            # Parent headings and short sections belong with the following body.
            groups[index : index + 2] = [(left, groups[index + 1][1])]
        elif index:
            groups[index - 1 : index + 1] = [(groups[index - 1][0], right)]
            index -= 1
        else:
            break  # A whole short document must still retain all its text.
    return groups


def chunk_document(document: ParsedPDF, config: ChunkConfig = ChunkConfig()) -> list[ChunkData]:
    text = document.text
    tokens = list(TOKEN.finditer(text))
    if not tokens:
        return []
    starts = [match.start() for match in tokens]
    sections = _section_spans(text, starts)
    minimum = min(80, max(1, config.size // 4))
    page_spans = []
    cursor = 0
    for page in document.pages:
        page_spans.append((cursor, cursor + len(page.text), page.number))
        cursor += len(page.text) + 2
    chunks = []
    for group_start, group_end in _groups(sections, minimum):
        start = group_start
        previous_end = start
        while start < group_end:
            end = min(start + config.size, group_end)
            if end < group_end:
                lower = start + max(config.overlap + 1, config.size * 3 // 4)
                for candidate in range(end, lower - 1, -1):
                    if tokens[candidate - 1].group() in (".", "!", "?"):
                        end = candidate
                        break
                # Rebalance a short tail rather than emitting a tiny final chunk.
                if group_end - (end - config.overlap) < minimum:
                    end = max(start + 1, group_end + config.overlap - minimum)
            char_start, char_end = tokens[start].start(), tokens[end - 1].end()
            pages = [
                number
                for left, right, number in page_spans
                if left < char_end and right > char_start
            ]
            intersecting = [span for span in sections if span[0] < end and span[1] > start]
            # A merged parent heading must not obscure its child's actual body section.
            primary = max(
                intersecting, key=lambda span: max(0, min(end, span[1]) - max(start, span[2]))
            )
            labels = list(dict.fromkeys(span[3] for span in intersecting if span[3] is not None))
            metadata = {
                "section": primary[3],
                "sections": labels,
                "page": pages[0] if pages else None,
                "page_start": pages[0] if pages else None,
                "page_end": pages[-1] if pages else None,
                "char_start": char_start,
                "char_end": char_end,
                "offset_basis": "cleaned_pdf_text",
                "token_count": end - start,
                "tokenizer": "unicode_lexical_v1",
                "overlap_tokens": max(0, previous_end - start),
            }
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks), content=text[char_start:char_end], metadata=metadata
                )
            )
            if end == group_end:
                break
            previous_end = end
            start = max(start + 1, end - config.overlap)
    return chunks
