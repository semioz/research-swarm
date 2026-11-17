"""Schemas shared by every module (and by teammates' integrations)."""

from __future__ import annotations

import uuid
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)


class ErrorDetail(BaseModel):
    code: str = Field(examples=["NOT_FOUND"])
    message: str = Field(examples=["Paper not found"])
    details: Any = None
    request_id: str = Field(examples=["9f1c2d3e4b5a69788796a5b4c3d2e1f0"])


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ProviderInfo(BaseModel):
    """Which implementation produced a response. `is_mock=true` means the data is NOT real."""

    integration: str = Field(examples=["agent"])
    name: str = Field(examples=["mock"])
    is_mock: bool
    available: bool = True


class Citation(BaseModel):
    """A source backing part of an answer. `ref` matches the [n] marker used in answer text."""

    ref: int = Field(ge=1, description="Citation number used as [ref] in the answer text")
    source_type: Literal["paper", "experiment", "web"] = "paper"
    title: str
    paper_id: uuid.UUID | None = None
    chunk_id: uuid.UUID | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    url: str | None = None
    snippet: str | None = Field(default=None, description="Quoted supporting text (short)")
    score: float | None = None
    experiment_project: str | None = Field(default=None, description="'entity/project' for runs")
    experiment_run_id: str | None = None


COMMON_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
    422: {"model": ErrorResponse, "description": "Request validation failed"},
    500: {"model": ErrorResponse, "description": "Unexpected server error"},
}
