"""Section-aware chunks with exact offsets into the cleaned PDF text.

Default 800/100 uses the documented Unicode lexical tokenizer below, not an
embedding model's BPE tokenizer. Dev 3 should tune these values for their model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.integrations.paper_pipeline.base import ChunkData
from app.modules.pipeline.pdf_parser import ParsedPDF

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-Z].{1,90}|"
    r"abstract|introduction|background|related work|methods?|methodology|"
    r"experiments?(?: and results)?|results?(?: and discussion)?|discussion|"
    r"conclusions?|limitations|references|acknowledg(?:e)?ments|appendix(?:\s+[A-Z])?)$",
    re.I,
)


@dataclass(frozen=True)
class ChunkConfig:
    size: int = 800
    overlap: int = 100

    def __post_init__(self) -> None:
        if self.size < 2 or not 0 <= self.overlap < self.size:
            raise ValueError("Chunk size must be >= 2 and overlap must be >= 0 and < size")


def chunk_document(document: ParsedPDF, config: ChunkConfig = ChunkConfig()) -> list[ChunkData]:
    text = document.text
    tokens = list(TOKEN.finditer(text))
    if not tokens:
        return []
    page_spans = []
    cursor = 0
    for page in document.pages:
        page_spans.append((cursor, cursor + len(page.text), page.number))
        cursor += len(page.text) + 2
    headings = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and len(stripped) <= 100 and HEADING.fullmatch(stripped):
            headings.append((offset + len(line) - len(line.lstrip()), stripped))
        offset += len(line)
    # Section boundaries are token indices, so punctuation and long sentences stay bounded.
    boundaries = {0}
    token_cursor = 0
    for heading_offset, _ in headings:
        while token_cursor < len(tokens) and tokens[token_cursor].start() < heading_offset:
            token_cursor += 1
        boundaries.add(token_cursor)
    boundaries = sorted(boundaries | {len(tokens)})
    chunks = []
    for section_start, section_end in zip(boundaries, boundaries[1:], strict=False):
        start = section_start
        while start < section_end:
            end = min(start + config.size, section_end)
            if end < section_end:
                # Prefer a sentence end in the final quarter without preventing progress.
                minimum = start + max(config.overlap + 1, config.size * 3 // 4)
                for candidate in range(end, minimum - 1, -1):
                    if tokens[candidate - 1].group() in (".", "!", "?"):
                        end = candidate
                        break
            char_start, char_end = tokens[start].start(), tokens[end - 1].end()
            pages = [
                number
                for left, right, number in page_spans
                if left < char_end and right > char_start
            ]
            section = next((label for pos, label in reversed(headings) if pos <= char_start), None)
            metadata = {
                "section": section,
                "page": pages[0] if pages else None,
                "page_start": pages[0] if pages else None,
                "page_end": pages[-1] if pages else None,
                "char_start": char_start,
                "char_end": char_end,
                "offset_basis": "cleaned_pdf_text",
                "token_count": end - start,
                "tokenizer": "unicode_lexical_v1",
                "overlap_tokens": min(config.overlap, end - start) if start > section_start else 0,
            }
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks), content=text[char_start:char_end], metadata=metadata
                )
            )
            if end == section_end:
                break
            start = max(start + 1, end - config.overlap)
    return chunks
