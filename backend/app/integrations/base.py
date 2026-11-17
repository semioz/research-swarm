"""Shared plumbing for integration services."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import ClassVar, TypeVar

from app.core.config import Settings
from app.core.errors import AppError
from app.db.session import SessionFactory
from app.schemas.common import ProviderInfo

logger = logging.getLogger(__name__)

T = TypeVar("T")


class IntegrationUnavailableError(AppError):
    status_code = 503
    code = "INTEGRATION_UNAVAILABLE"
    message = "This integration is not configured on the server"


class IntegrationTimeoutError(AppError):
    status_code = 504
    code = "INTEGRATION_TIMEOUT"
    message = "The integration did not respond in time"


class IntegrationError(AppError):
    """Raise this from a real implementation when an upstream call fails (arXiv down, ...)."""

    status_code = 502
    code = "INTEGRATION_ERROR"
    message = "The integration failed to process the request"


@dataclass(frozen=True)
class ProviderContext:
    """Passed to every provider constructor."""

    settings: Settings
    session_factory: SessionFactory


class IntegrationService(ABC):
    """Base class for every pluggable module implementation."""

    kind: ClassVar[str] = "unknown"
    provider_name: ClassVar[str] = "unnamed"
    is_mock: ClassVar[bool] = False
    available: ClassVar[bool] = True

    def __init__(self, context: ProviderContext) -> None:
        self.context = context

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            integration=self.kind,
            name=self.provider_name,
            is_mock=self.is_mock,
            available=self.available,
        )

    async def aclose(self) -> None:
        """Release resources (HTTP clients, ...). Called on application shutdown."""


class DisabledMixin:
    """Used by the 'disabled' providers: every call raises a clear 503."""

    provider_name: ClassVar[str] = "disabled"
    available: ClassVar[bool] = False
    kind: ClassVar[str]

    def _unavailable(self) -> IntegrationUnavailableError:
        return IntegrationUnavailableError(
            f"The '{self.kind}' integration is not configured on this server",
            details={"integration": self.kind},
        )


def ensure_available(service: IntegrationService) -> None:
    if not service.available:
        raise IntegrationUnavailableError(
            f"The '{service.kind}' integration is not configured on this server",
            details={"integration": service.kind},
        )


async def call_integration(
    service: IntegrationService, awaitable: Awaitable[T], *, timeout: float | None = None
) -> T:
    """Await an integration call, translating timeouts / unexpected errors into API errors."""
    try:
        if timeout is None:
            return await awaitable
        return await asyncio.wait_for(awaitable, timeout=timeout)
    except AppError:
        raise
    except TimeoutError as exc:
        raise IntegrationTimeoutError(
            f"The '{service.kind}' integration timed out",
            details={"integration": service.kind, "timeout_seconds": timeout},
        ) from exc
    except Exception as exc:
        logger.exception("Integration '%s' (%s) failed", service.kind, service.provider_name)
        raise IntegrationError(
            f"The '{service.kind}' integration failed",
            details={"integration": service.kind, "provider": service.provider_name},
        ) from exc
