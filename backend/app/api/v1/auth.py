from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import CurrentUser, DbSession, SettingsDep
from app.schemas.auth import AuthResponse, LoginRequest, RegisterRequest, UserOut
from app.schemas.common import ErrorResponse
from app.services import auth as auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse, "description": "EMAIL_ALREADY_REGISTERED"}},
)
async def register(data: RegisterRequest, db: DbSession, settings: SettingsDep) -> AuthResponse:
    return await auth_service.register(db, settings, data)


@router.post(
    "/login",
    response_model=AuthResponse,
    responses={401: {"model": ErrorResponse, "description": "INVALID_CREDENTIALS"}},
)
async def login(data: LoginRequest, db: DbSession, settings: SettingsDep) -> AuthResponse:
    return await auth_service.login(db, settings, data)


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)
