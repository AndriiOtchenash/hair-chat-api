#!/usr/bin/env bash
# Dev Postgres for the codespace: pgvector/pg16 in docker-in-docker, named volume so the
# data survives a container recreate. Idempotent — runs on every codespace start.
set -euo pipefail

CONTAINER=hair-db
VOLUME=hair-db-data
IMAGE=pgvector/pgvector:pg16

if [ -n "${DATABASE_URL:-}" ]; then
  echo "[db] DATABASE_URL is set (external database) — local container not started"
  exit 0
fi

if ! docker info >/dev/null 2>&1; then
  echo "[db] docker is not available — skipped"
  exit 0
fi

if [ -z "$(docker ps -aq -f "name=^${CONTAINER}$")" ]; then
  echo "[db] creating ${CONTAINER} (${IMAGE})"
  docker run -d --name "${CONTAINER}" \
    -p 5432:5432 \
    -e POSTGRES_PASSWORD=postgres \
    -e POSTGRES_DB=hair_chat \
    -v "${VOLUME}:/var/lib/postgresql/data" \
    --restart unless-stopped \
    "${IMAGE}" >/dev/null
else
  echo "[db] starting ${CONTAINER}"
  docker start "${CONTAINER}" >/dev/null
fi

for _ in $(seq 1 30); do
  if docker exec "${CONTAINER}" pg_isready -U postgres -d hair_chat >/dev/null 2>&1; then
    echo "[db] ready on localhost:5432/hair_chat"
    exit 0
  fi
  sleep 1
done

echo "[db] WARN: ${CONTAINER} did not become ready within 30s; check 'docker logs ${CONTAINER}'"
