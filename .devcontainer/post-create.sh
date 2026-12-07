#!/usr/bin/env bash
# One-time setup of a fresh codespace. Keep every step idempotent: this script is also the
# documentation of what a working dev environment needs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "${HERE}")"

echo "[post-create] uv"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="${HOME}/.local/bin:${PATH}"

echo "[post-create] claude code"
curl -fsSL https://claude.ai/install.sh | bash

echo "[post-create] sibling repo hair-chat-web"
[ -d /workspaces/hair-chat-web ] \
  || git clone https://github.com/AndriiOtchenash/hair-chat-web /workspaces/hair-chat-web

echo "[post-create] dev database"
bash "${HERE}/post-start.sh"

echo "[post-create] dependencies"
cd "${REPO}"
uv sync

echo "[post-create] migrations"
uv run alembic upgrade head \
  || echo "[post-create] WARN: alembic upgrade failed — run 'uv run alembic upgrade head' by hand"

echo "[post-create] done"
