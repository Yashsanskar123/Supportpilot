#!/usr/bin/env python3
"""One-time setup for running SupportPilot with Docker. Safe to run again.

1. Creates .env from .env.example with a random APP_SECRET. An existing .env is never changed.
2. Creates the three Docker data volumes. Existing volumes and their data are kept.

Uses only the standard library, so it works on Windows, macOS and Linux.
"""
from __future__ import annotations

import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOLUMES = {
    "PGDATA_VOLUME": "supportpilot_pgdata",
    "UPLOADS_VOLUME": "supportpilot_uploads",
    "HFCACHE_VOLUME": "supportpilot_hfcache",
}


def ensure_env_file() -> Path:
    env = ROOT / ".env"
    if env.exists():
        print(".env already exists: left unchanged.")
        return env
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    text = re.sub(r"(?m)^APP_SECRET=.*$", f"APP_SECRET={secrets.token_urlsafe(48)}", text)
    env.write_text(text, encoding="utf-8")
    print(".env created with a random APP_SECRET.")
    return env


def volume_names(env: Path) -> list[str]:
    """The names docker compose will use: the value in .env if set, else the default."""
    text = env.read_text(encoding="utf-8-sig")
    names = []
    for key, default in VOLUMES.items():
        found = re.findall(rf"(?m)^{key}=[ \t]*([^\s#]+)", text)
        names.append(found[-1].strip("\"'") if found else default)
    return names


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def main() -> int:
    env = ensure_env_file()
    if shutil.which("docker") is None:
        print("Docker was not found. Install Docker Desktop, then run this again.")
        return 1
    for name in volume_names(env):
        if docker("volume", "inspect", name).returncode == 0:
            print(f"Volume {name}: already there, data kept.")
            continue
        created = docker("volume", "create", name)
        if created.returncode != 0:
            print(f"Could not create volume {name}. Is Docker running?\n{created.stderr.strip()}")
            return 1
        print(f"Volume {name}: created.")
    print("\nNext: set ADMIN_PASSWORD and GROQ_API_KEY in .env, then run:")
    print("  docker compose -f infra/docker-compose.yml --env-file .env up --build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
