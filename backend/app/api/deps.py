"""Shared FastAPI dependencies: auth and rate limiting."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.exceptions import UnauthorizedError
from app.core.security import decode_access_token
from app.db.database import get_db
from app.db.models import User

_bearer = HTTPBearer(auto_error=False)


def require_admin(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)
) -> User:
    if creds is None:
        raise UnauthorizedError("Authentication required.")
    try:
        payload = decode_access_token(creds.credentials)
        import uuid

        user = db.get(User, uuid.UUID(payload["sub"]))
    except (jwt.PyJWTError, KeyError, ValueError):
        raise UnauthorizedError("Invalid or expired token.")
    if user is None or user.role != "admin":
        raise UnauthorizedError("Invalid or expired token.")
    return user


class RateLimiter:
    """Sliding-window limiter keyed by client IP.

    DEVELOPMENT LIMITATION: state is in process memory, so limits are per worker and reset on
    restart. For multi-worker deployments use a shared store (e.g. Redis) or an API gateway.
    """

    def __init__(self, name: str, per_minute_getter):
        self.name = name
        self._limit = per_minute_getter
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, request: Request) -> None:
        limit = self._limit()
        if limit <= 0:
            return
        key = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= limit:
                retry = int(60 - (now - hits[0])) + 1
                raise HTTPException(status_code=429, detail="Too many requests.", headers={"Retry-After": str(retry)})
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


from app.core.config import get_settings  # noqa: E402

chat_limiter = RateLimiter("chat", lambda: get_settings().rate_limit_chat_per_minute)
login_limiter = RateLimiter("login", lambda: get_settings().rate_limit_login_per_minute)


# Plain functions (not callable instances) so FastAPI can resolve the `Request` annotation.
def limit_chat(request: Request) -> None:
    chat_limiter.check(request)


def limit_login(request: Request) -> None:
    login_limiter.check(request)
