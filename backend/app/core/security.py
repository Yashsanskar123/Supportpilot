"""Password hashing and JWT helpers."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from app.core.config import get_settings

ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    # bcrypt only considers the first 72 bytes; we reject longer inputs at the API layer.
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def validate_new_password(password: str, email: str) -> None:
    """The one password rule, used wherever a person or an admin chooses a password."""
    from app.core.exceptions import ValidationFailed

    if len(password) < 10:
        raise ValidationFailed("The password must be at least 10 characters long.")
    if len(password.encode("utf-8")) > 72:
        raise ValidationFailed("The password is too long (72 bytes at most).")
    if password.strip().lower() in {email.strip().lower(), email.split("@")[0].strip().lower()}:
        raise ValidationFailed("The password must not be the same as the email address.")
    if len(set(password)) < 4:
        raise ValidationFailed("The password is too repetitive. Use a mix of different characters.")


def create_access_token(user_id: uuid.UUID, role: str = "admin", token_version: int = 0) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "role": role,
        "tv": token_version,  # must match the user's current token_version
        "jti": uuid.uuid4().hex,  # lets a single sign-out revoke exactly this token
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_ttl_minutes),
    }
    return jwt.encode(payload, settings.app_secret, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Raises jwt.PyJWTError if the token is invalid or expired."""
    return jwt.decode(token, get_settings().app_secret, algorithms=[ALGORITHM])
