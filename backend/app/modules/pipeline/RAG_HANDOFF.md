# Developer 3 handoff

The pipeline returns the existing `ChunkData` objects. The backend persists them
and supplies database chunk IDs, text and metadata to `RetrievalService.index_chunks()`.
Developer 2 does not generate embeddings or perform retrieval.

Default sizing is **800 Unicode lexical tokens with 100-token overlap**. The local
regex tokenizer is `\w+|[^\w\s]`; `token_count` is exact for this tokenizer, not for
your embedding model. Section boundaries take priority and reset overlap to zero.
Long sections use overlap and prefer sentence endings near the size limit. Chunks
can cross pages. Configure with `ChunkConfig(size=..., overlap=...)`.

| Field | Meaning |
| --- | --- |
| `chunk_index` | Sequential per paper, starting at zero; a model field. |
| `metadata.section` | Detected heading, or null when unknown. |
| `page`, `page_start`, `page_end` | One-based PDF page numbers; end is inclusive. |
| `char_start`, `char_end` | Offsets into the cleaned complete document; end is exclusive. |
| `offset_basis` | `cleaned_pdf_text`; offsets are not PDF bytes. |
| `token_count`, `tokenizer` | Lexical count and `unicode_lexical_v1`. |
| `overlap_tokens` | Tokens repeated from the previous chunk within this section. |

PyMuPDF cannot guarantee multi-column reading order, equations, tables or figure
content. Headings and margin-noise removal are heuristic. Image-only scans need
OCR; password-protected, invalid and inaccessible PDFs fail explicitly.

Once the embedding model is available, test:

1. Actual model token lengths including any prefixes, especially math, code and
   non-Latin text; agree chunk sizing before applying truncation.
2. One stored embedding per chunk, matching IDs, metadata, model and dimensions;
   repeat indexing without duplicate vectors.
3. Retrieval of known passages from a real paper, with correct page/section
   citations across chunk and page boundaries.
4. Re-ingestion replacing old chunks and corresponding vectors cleanly through
   the existing backend orchestration.

Automated coverage confirms every lexical token in representative cleaned
scientific text survives chunking, including headings, symbols and formulas.
