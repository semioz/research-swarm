"""rag: fix embedding dimension (bge-m3, 1024), add HNSW and full-text indexes

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-25

Owned by the RAG module (Developer 3).

* paper_chunks.embedding becomes vector(1024). Vectors with another dimension cannot be cast,
  so they are cleared first (re-embed with `python -m app.modules.rag.reindex`).
* HNSW cosine index for semantic search.
* GIN expression index on to_tsvector('english', content) for the lexical half of hybrid
  search. An expression index (instead of a stored tsvector column) needs no ORM mapping and
  no change to the pipeline's write path.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DIM = 1024


def upgrade() -> None:
    op.execute(
        "UPDATE paper_chunks SET embedding = NULL, embedding_model = NULL "
        f"WHERE embedding IS NOT NULL AND vector_dims(embedding) <> {DIM}"
    )
    op.execute(f"ALTER TABLE paper_chunks ALTER COLUMN embedding TYPE vector({DIM})")
    op.execute(
        "CREATE INDEX ix_paper_chunks_embedding_hnsw ON paper_chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)"
    )
    op.execute(
        "CREATE INDEX ix_paper_chunks_content_fts ON paper_chunks "
        "USING gin (to_tsvector('english', content))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_paper_chunks_content_fts")
    op.execute("DROP INDEX IF EXISTS ix_paper_chunks_embedding_hnsw")
    op.execute("ALTER TABLE paper_chunks ALTER COLUMN embedding TYPE vector")
