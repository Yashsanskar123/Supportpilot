"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from app.api.routes import auth, chat, conversations, documents, escalation, evaluation, health, knowledge_base, overview, settings
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.security import hash_password
from app.db.database import get_sessionmaker
from app.db.models import User
from app.services.settings_service import get_assistant_settings

logger = logging.getLogger(__name__)


def bootstrap(admin_email: str, admin_password: str) -> bool:
    """Creates the settings row and, if no user exists, the first admin. Returns True if a user was created."""
    created = False
    with get_sessionmaker()() as db:
        get_assistant_settings(db)
        if db.scalar(select(User.id).limit(1)) is None:
            if admin_password:
                db.add(User(email=admin_email.strip().lower(), password_hash=hash_password(admin_password), role="admin"))
                db.commit()
                created = True
            else:
                logger.warning("No admin user exists and ADMIN_PASSWORD is not set. Run: python -m app.cli create-admin")
    return created


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    configure_logging(s.log_level)
    try:
        if bootstrap(s.admin_email, s.admin_password):
            logger.info("Created initial admin user %s", s.admin_email)
    except Exception:
        logger.exception("Startup bootstrap failed - has `alembic upgrade head` been run?")
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="SupportPilot API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origin_list,
        allow_credentials=False,  # bearer tokens, not cookies
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    register_exception_handlers(app)
    for module in (health, auth, chat, documents, knowledge_base, conversations, escalation, settings, overview, evaluation):
        app.include_router(module.router)
    return app


app = create_app()
