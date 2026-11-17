from __future__ import annotations

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import AuthenticationError, ConflictError
from app.core.security import create_access_token, hash_password, verify_password
from app.models import User
from app.repositories.users import UserRepository
from app.schemas.auth import AuthResponse, LoginRequest, RegisterRequest, UserOut


def _auth_response(user: User, settings: Settings) -> AuthResponse:
    token, expires_in = create_access_token(user.id, settings)
    return AuthResponse(
        access_token=token, expires_in=expires_in, user=UserOut.model_validate(user)
    )


async def register(db: AsyncSession, settings: Settings, data: RegisterRequest) -> AuthResponse:
    users = UserRepository(db)
    if await users.get_by_email(data.email):
        raise ConflictError("Email is already registered", code="EMAIL_ALREADY_REGISTERED")
    try:
        user = await users.create(
            email=data.email, password_hash=hash_password(data.password), full_name=data.full_name
        )
        await db.commit()
    except IntegrityError as exc:  # concurrent registration with the same email
        await db.rollback()
        raise ConflictError("Email is already registered", code="EMAIL_ALREADY_REGISTERED") from exc
    return _auth_response(user, settings)


async def login(db: AsyncSession, settings: Settings, data: LoginRequest) -> AuthResponse:
    user = await UserRepository(db).get_by_email(data.email)
    if not verify_password(data.password, user.password_hash if user else None) or user is None:
        raise AuthenticationError("Invalid email or password", code="INVALID_CREDENTIALS")
    if not user.is_active:
        raise AuthenticationError("Account is disabled", code="ACCOUNT_DISABLED")
    return _auth_response(user, settings)
