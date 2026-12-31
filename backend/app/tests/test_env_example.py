"""A fresh install copies .env.example to .env, so the app must start with it exactly as shipped."""

from pathlib import Path

import pytest

from app.core.config import Settings

EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="repository root is not available (e.g. inside the image)")
def test_env_example_loads_as_environment_variables(monkeypatch):
    # docker compose passes the file to the backend as environment variables, including the empty ones.
    for line in EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            monkeypatch.setenv(key, value.split(" #")[0].strip())
    settings = Settings(_env_file=None)
    assert settings.llm_price_input_per_1m is None and settings.llm_price_output_per_1m is None


def test_a_real_price_is_still_read(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_1M", "0.15")
    assert Settings(_env_file=None).llm_price_input_per_1m == 0.15
