from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ExperimentConnection


class ExperimentConnectionRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list(self, user_id: uuid.UUID) -> Sequence[ExperimentConnection]:
        rows = await self.db.scalars(
            select(ExperimentConnection)
            .where(ExperimentConnection.user_id == user_id)
            .order_by(ExperimentConnection.created_at.desc())
        )
        return rows.all()

    async def find(
        self, user_id: uuid.UUID, provider: str, entity: str, project: str
    ) -> ExperimentConnection | None:
        rows = await self.db.scalars(
            select(ExperimentConnection).where(
                ExperimentConnection.user_id == user_id,
                ExperimentConnection.provider == provider,
                ExperimentConnection.entity == entity,
                ExperimentConnection.project == project,
            )
        )
        return rows.first()

    async def get(
        self, connection_id: uuid.UUID, user_id: uuid.UUID
    ) -> ExperimentConnection | None:
        connection = await self.db.get(ExperimentConnection, connection_id)
        if connection is None or connection.user_id != user_id:
            return None
        return connection

    async def create(
        self,
        *,
        user_id: uuid.UUID,
        provider: str,
        entity: str,
        project: str,
        display_name: str | None,
    ) -> ExperimentConnection:
        connection = ExperimentConnection(
            user_id=user_id,
            provider=provider,
            entity=entity,
            project=project,
            display_name=display_name,
        )
        self.db.add(connection)
        await self.db.flush()
        return connection

    async def delete(self, connection: ExperimentConnection) -> None:
        await self.db.delete(connection)
