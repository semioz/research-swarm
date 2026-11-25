"""Developer 3 — RAG module: bge-m3 embeddings in pgvector, hybrid (vector + Postgres FTS)
search fused with RRF, cross-encoder reranking and citation helpers.

Enable with ``RETRIEVAL_PROVIDER=app.modules.rag.service:PgVectorRetrievalService``.
"""
