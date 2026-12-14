"""Test fixtures.

Tests run against a real PostgreSQL + pgvector database (TEST_DATABASE_URL) because retrieval depends on
pgvector and full-text search. The LLM is always a scripted mock and embeddings are the deterministic
hash embedder, so the suite makes no network calls and costs nothing.
"""

from __future__ import annotations

import os
import tempfile

# Must be set before the application settings are first read.
_TEST_DB = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://supportpilot:supportpilot@localhost:5432/supportpilot_test"
)
os.environ.update(
    DATABASE_URL=_TEST_DB,
    ALEMBIC_DATABASE_URL=_TEST_DB,
    APP_ENV="test",
    EMBEDDING_PROVIDER="hash",
    ADMIN_PASSWORD="",
    UPLOAD_DIR=tempfile.mkdtemp(prefix="sp-uploads-"),
    RATE_LIMIT_CHAT_PER_MINUTE="0",
    RATE_LIMIT_LOGIN_PER_MINUTE="0",
    QUARANTINE_SUSPICIOUS_CHUNKS="true",
)

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.core.security import hash_password  # noqa: E402
from app.db.database import get_engine, get_sessionmaker  # noqa: E402
from app.db.models import User  # noqa: E402
from app.providers.embeddings import HashEmbedder, set_embedder  # noqa: E402
from app.providers.llm import set_llm  # noqa: E402

TABLES = "messages, escalations, conversations, chunks, documents, eval_runs, assistant_settings, users"


@pytest.fixture(scope="session", autouse=True)
def _schema():
    cfg = Config("alembic.ini")
    with get_engine().begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    command.upgrade(cfg, "head")
    yield


@pytest.fixture(autouse=True)
def _clean_state():
    with get_engine().begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE"))
    set_embedder(HashEmbedder(384))
    set_llm(None)
    from app.api.deps import chat_limiter, login_limiter

    chat_limiter.reset()
    login_limiter.reset()
    yield
    set_llm(None)
    set_embedder(None)


@pytest.fixture
def db():
    with get_sessionmaker()() as session:
        yield session


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def admin_headers(client, db):
    db.add(User(email="admin@test.local", password_hash=hash_password("correct-horse-battery"), role="admin"))
    db.commit()
    r = client.post("/api/auth/login", json={"email": "admin@test.local", "password": "correct-horse-battery"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
