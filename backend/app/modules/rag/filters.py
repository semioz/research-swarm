"""Validation of ``RetrievalQuery.filters`` (a free-form dict in the shared contract)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StringConstraints
from pydantic import ValidationError as PydanticValidationError

from app.core.errors import BadRequestError

SearchMode = Literal["hybrid", "vector", "lexical"]
_Term = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class _FilterModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: SearchMode = "hybrid"
    rerank: StrictBool | None = None
    year_from: Annotated[StrictInt, Field(ge=1900, le=2100)] | None = None
    year_to: Annotated[StrictInt, Field(ge=1900, le=2100)] | None = None
    sources: list[Literal["arxiv", "semantic_scholar", "manual", "mock"]] = Field(
        default_factory=list, max_length=4
    )
    categories: list[_Term] = Field(default_factory=list, max_length=20)
    sections: list[_Term] = Field(default_factory=list, max_length=20)
    max_per_paper: Annotated[StrictInt, Field(ge=1, le=50)] | None = None


@dataclass(frozen=True)
class RetrievalFilters:
    mode: SearchMode = "hybrid"
    rerank: bool | None = None
    year_from: int | None = None
    year_to: int | None = None
    sources: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    max_per_paper: int | None = None

    @property
    def uses_vectors(self) -> bool:
        return self.mode in ("hybrid", "vector")

    @property
    def uses_lexical(self) -> bool:
        return self.mode in ("hybrid", "lexical")


SUPPORTED_FILTERS = tuple(_FilterModel.model_fields)


def parse_filters(raw: dict | None) -> RetrievalFilters:
    """Validate the filters dict; unknown keys or wrong types raise 400 BAD_REQUEST."""
    try:
        model = _FilterModel.model_validate(raw or {})
    except PydanticValidationError as exc:
        # Never echo the input back; only locations and messages.
        details = [
            {"loc": [str(p) for p in err.get("loc", ())], "msg": err.get("msg", "")}
            for err in exc.errors()
        ]
        raise BadRequestError(
            f"Invalid retrieval filters (supported: {', '.join(SUPPORTED_FILTERS)})",
            code="INVALID_FILTERS",
            details=details,
        ) from None
    if model.year_from and model.year_to and model.year_from > model.year_to:
        raise BadRequestError(
            "filters.year_from must be <= filters.year_to", code="INVALID_FILTERS"
        )
    return RetrievalFilters(
        mode=model.mode,
        rerank=model.rerank,
        year_from=model.year_from,
        year_to=model.year_to,
        sources=tuple(dict.fromkeys(model.sources)),
        categories=tuple(dict.fromkeys(model.categories)),
        sections=tuple(dict.fromkeys(model.sections)),
        max_per_paper=model.max_per_paper,
    )
