# hair-chat-api
Backend for a multilingual hair-care chatbot: FastAPI, PostgreSQL/pgvector, RAG, LLM fallback

## Run locally (Codespaces / devcontainer)
A fresh codespace is ready to run: `.devcontainer/post-create.sh` installs uv, syncs
dependencies, starts the dev Postgres (`hair-db`, pgvector/pg16, named volume `hair-db-data`)
and applies the migrations. `.devcontainer/post-start.sh` brings that container back up on
every codespace start, so only the app itself is left to launch:

```bash
uv run uvicorn app.main:app --reload       # http://localhost:8000/health
uv run pytest tests/unit                   # integration: uv run pytest tests/integration (Docker)
```

API keys come from Codespaces secrets (Settings > Codespaces). A local `.env` is optional and
only for overrides: `cp .env.example .env`; blank values fall back to the defaults in
`app/core/config.py`.

Setting `DATABASE_URL` (e.g. a Neon URL) makes the scripts skip the local container and use
that database instead. Without it the default is
`postgresql+asyncpg://postgres:postgres@localhost:5432/hair_chat`.

Doing it by hand (outside a codespace, or to recreate the database):

```bash
uv sync                                    # install deps from uv.lock into .venv
bash .devcontainer/post-start.sh           # start hair-db and wait for it
uv run alembic upgrade head                # apply migrations
```
