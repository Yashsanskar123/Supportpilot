"""Team management: every dashboard user is an admin. Passwords set here are temporary."""

from __future__ import annotations

import re
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.exceptions import ConflictError, NotFoundError, ValidationFailed
from app.core.security import hash_password, validate_new_password
from app.db.database import get_db
from app.db.models import User
from app.schemas.common import CreateUserRequest, ResetPasswordRequest, TeamMember

router = APIRouter(prefix="/api/users", tags=["team"])
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _member(user: User, me: User) -> TeamMember:
    out = TeamMember.model_validate(user)
    out.is_you = user.id == me.id
    return out


def _get(db: Session, user_id: uuid.UUID) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found.")
    return user


@router.get("", response_model=list[TeamMember])
def list_users(me: User = Depends(require_admin), db: Session = Depends(get_db)):
    users = db.scalars(select(User).order_by(User.created_at)).all()
    return [_member(u, me) for u in users]


@router.post("", response_model=TeamMember, status_code=201)
def create_user(body: CreateUserRequest, me: User = Depends(require_admin), db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if not _EMAIL.match(email):
        raise ValidationFailed("Enter a valid email address.")
    validate_new_password(body.password, email)
    if db.scalar(select(User.id).where(User.email == email)) is not None:
        raise ConflictError("A user with this email already exists.")
    user = User(email=email, password_hash=hash_password(body.password), role="admin", must_change_password=True)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two admins adding the same address at the same moment
        db.rollback()
        raise ConflictError("A user with this email already exists.")
    return _member(user, me)


@router.post("/{user_id}/deactivate", response_model=TeamMember)
def deactivate(user_id: uuid.UUID, me: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = _get(db, user_id)
    if user.id == me.id:
        raise ValidationFailed("You cannot deactivate your own account.")
    active_admins = db.scalar(select(func.count()).select_from(User).where(User.is_active.is_(True), User.role == "admin")) or 0
    if user.is_active and active_admins <= 1:
        raise ValidationFailed("At least one active admin is required.")
    user.is_active = False
    user.token_version = (user.token_version or 0) + 1  # their open sessions stop working at once
    db.commit()
    return _member(user, me)


@router.post("/{user_id}/reactivate", response_model=TeamMember)
def reactivate(user_id: uuid.UUID, me: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = _get(db, user_id)
    user.is_active = True
    db.commit()
    return _member(user, me)


@router.post("/{user_id}/reset-password", response_model=TeamMember)
def reset_password(user_id: uuid.UUID, body: ResetPasswordRequest, me: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = _get(db, user_id)
    if user.id == me.id:
        raise ValidationFailed("Use Change password for your own account.")
    validate_new_password(body.password, user.email)
    user.password_hash = hash_password(body.password)
    user.must_change_password = True
    user.token_version = (user.token_version or 0) + 1
    db.commit()
    return _member(user, me)
