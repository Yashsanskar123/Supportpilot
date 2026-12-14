"""Logging setup with secret redaction."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERNS = [
    re.compile(r"(gsk_[A-Za-z0-9]{10,})"),  # Groq keys
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(password['\"]?\s*[:=]\s*)['\"]?[^\s,'\"}]+", re.IGNORECASE),
]


class RedactingFilter(logging.Filter):
    """Masks API keys, bearer tokens and passwords that may leak into log lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        for pattern in _SECRET_PATTERNS:
            if pattern.groups:
                message = pattern.sub(lambda m: (m.group(1) if pattern.groups and m.lastindex else "") + "***", message)
            else:
                message = pattern.sub("***", message)
        record.msg, record.args = message, ()
        return True


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    logging.getLogger("httpx").setLevel(logging.WARNING)
