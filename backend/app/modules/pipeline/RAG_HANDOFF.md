# Developer 3 handoff

The pipeline returns the existing `ChunkData` objects. The backend persists them
and supplies database chunk IDs, text and metadata to `RetrievalService.index_chunks()`.
Developer 2 does not generate embeddings or perform retrieval.

Default sizing is **800 Unicode lexical tokens with 100-token overlap**. The local
regex tokenizer is `\w+|[^\w\s]`; `token_count` is exact for this tokenizer, not for
your embedding model. Substantial section boundaries reset overlap to zero;
small sections/heading-only segments merge with adjacent body text before splitting.
Long sections use overlap and prefer sentence endings near the size limit. Chunks
can cross pages. Configure with `ChunkConfig(size=..., overlap=...)`.

| Field | Meaning |
| --- | --- |
| `chunk_index` | Sequential per paper, starting at zero; a model field. |
| `metadata.section` | Section contributing the most body text, or null when unknown. |
| `metadata.sections` | Ordered section labels covered, including merged short sections. |
| `page`, `page_start`, `page_end` | One-based PDF page numbers; end is inclusive. |
| `char_start`, `char_end` | Offsets into the cleaned complete document; end is exclusive. |
| `offset_basis` | `cleaned_pdf_text`; offsets are not PDF bytes. |
| `token_count`, `tokenizer` | Lexical count and `unicode_lexical_v1`. |
| `overlap_tokens` | Tokens repeated from the previous chunk in the same merged group. |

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


## Quality update and existing indexes (25 November 2026)

Current models reported by Developer 3: `BAAI/bge-m3` and `bge-reranker-v2-m3`.
The chunk maximum stays at 800 lexical tokens, including after merging; the
100-token overlap is unchanged. Actual combined query/passage token limits must
still be checked with the reranker's tokenizer, especially for formulas or
non-Latin text. Developer 2 has not modified either RAG model or its code.

False headings and PDF artifact normalization change cleaned text and chunk
boundaries. Previously processed papers therefore require controlled reprocessing
and rebuilding their chunk embeddings/index entries. Use the existing ingestion
and RAG orchestration when the team elects to migrate; no automatic data migration
or reindexing runs as part of this update. Validate retrieval/citations after that
pass and ensure old vectors are not associated with the new chunk ordering.

Unknown numbered headings need standalone block context. A whole document with
very little extractable text can still yield one short chunk. Ambiguous numeric
table data is retained rather than dropped or assigned invented column labels.
