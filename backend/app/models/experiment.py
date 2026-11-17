from __future__ import annotations

import uuid

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPrimaryKeyMixin


class ExperimentConnection(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """A W&B project a user has linked to their workspace.

    Only a pointer is stored. W&B stays the source of truth for runs and metrics, and the
    W&B API key lives in server configuration (WANDB_API_KEY), never in this table.
    """

    __tablename__ = "experiment_connections"
    __table_args__ = (UniqueConstraint("user_id", "provider", "entity", "project"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(32), default="wandb", nullable=False)
    entity: Mapped[str] = mapped_column(String(128), nullable=False)
    project: Mapped[str] = mapped_column(String(128), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(255))
