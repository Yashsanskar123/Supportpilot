#!/usr/bin/env bash
# Starts the sandbox-local Postgres (port 5433) used for development/tests here.
# Not needed when using docker compose (see infra/docker-compose.yml).
set -e
PGBIN=/usr/lib/postgresql/16/bin
if pg_isready -h localhost -p 5433 >/dev/null 2>&1; then echo "already running"; exit 0; fi
su postgres -c "$PGBIN/pg_ctl -D /var/lib/spdev -o '-p 5433 -k /tmp' -l /tmp/pg.log start" >/dev/null
for i in $(seq 1 20); do pg_isready -h localhost -p 5433 >/dev/null 2>&1 && echo "started" && exit 0; sleep 1; done
echo "failed to start; see /tmp/pg.log" >&2; exit 1
