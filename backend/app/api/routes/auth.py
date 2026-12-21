from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.deps import current_session, limit_login
from app.core.exceptions import UnauthorizedError, ValidationFailed
from app.core.security import create_access_token, hash_password, validate_new_password, verify_password
from app.db.database import get_db
from app.db.models import RevokedToken, User
from app.schemas.common import ChangePasswordRequest, LoginRequest, TokenResponse, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Verified against when the email is unknown, so response time does not reveal valid emails.
_DUMMY_HASH = hash_password("dummy-password-for-timing")


def _token_for(user: User) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user.id, user.role, user.token_version or 0),
        email=user.email,
        must_change_password=bool(user.must_change_password),
    )


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(limit_login)])
def login(body: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    # A deactivated account gets the same message as a wrong password: the response does not say which accounts exist.
    if not user or not ok or not user.is_active:
        raise UnauthorizedError("Incorrect email or password.")
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    return _token_for(user)


@router.get("/me", response_model=UserOut)
def me(session: tuple[User, dict] = Depends(current_session)) -> User:
    return session[0]


@router.post("/logout", status_code=204, response_class=Response)
def logout(session: tuple[User, dict] = Depends(current_session), db: Session = Depends(get_db)) -> Response:
    """Ends THIS session: the token is revoked, so it stops working even before it would have expired."""
    user, claims = session
    now = datetime.now(timezone.utc)
    db.execute(delete(RevokedToken).where(RevokedToken.expires_at < now))  # tidy up tokens that expired anyway
    if claims.get("jti"):
        db.merge(RevokedToken(jti=claims["jti"], expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc)))
    else:
        user.token_version = (user.token_version or 0) + 1  # an older token that cannot be revoked singly: end all sessions
    db.commit()
    return Response(status_code=204)


@router.post("/change-password", response_model=TokenResponse)
def change_password(body: ChangePasswordRequest, session: tuple[User, dict] = Depends(current_session), db: Session = Depends(get_db)) -> TokenResponse:
    """Changes the caller's password and signs out every other session. Returns a fresh token for this one.

    A wrong current password is a 422, never a 401: the dashboard treats any 401 as "session expired" and signs out."""
    user, _ = session
    if not verify_password(body.current_password, user.password_hash):
        raise ValidationFailed("The current password is incorrect.")
    if body.new_password == body.current_password:
        raise ValidationFailed("Choose a password you have not used just now.")
    validate_new_password(body.new_password, user.email)
    user.password_hash = hash_password(body.new_password)
    user.token_version = (user.token_version or 0) + 1
    user.must_change_password = False
    db.commit()
    return _token_for(user)
