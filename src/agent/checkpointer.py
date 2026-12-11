"""Checkpointer lifecycle helpers for persistent HITL pause/resume state."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg_pool import AsyncConnectionPool


def resolve_checkpoint_backend(checkpoint_db_url: str | None) -> str:
    """Return 'postgres' when a Postgres connection URL is configured, else 'sqlite'."""
    if checkpoint_db_url:
        normalized = checkpoint_db_url.strip().lower()
        if normalized.startswith(("postgres://", "postgresql://")):
            return "postgres"
    return "sqlite"


@asynccontextmanager
async def open_sqlite_checkpointer(
    db_path: str | Path = ".checkpoints/agent.sqlite",
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open and initialize an async SQLite checkpointer for LangGraph threads."""
    db_str = str(db_path)
    if db_str != ":memory:" and not db_str.startswith("file:"):
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(db_str) as saver:
        await saver.setup()
        yield saver


@asynccontextmanager
async def open_postgres_checkpointer(
    db_url: str,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Open and initialize an async Postgres checkpointer backed by a connection pool."""
    async with AsyncConnectionPool(
        conninfo=db_url,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        yield saver


@asynccontextmanager
async def open_checkpointer(
    checkpoint_db_url: str | None = None,
    checkpoint_db_path: str | Path = ".checkpoints/agent.sqlite",
) -> AsyncIterator[Any]:
    """Open a Postgres checkpointer when CHECKPOINT_DB_URL is set, else SQLite."""
    if resolve_checkpoint_backend(checkpoint_db_url) == "postgres":
        assert checkpoint_db_url is not None
        async with open_postgres_checkpointer(checkpoint_db_url.strip()) as saver:
            yield saver
        return

    async with open_sqlite_checkpointer(checkpoint_db_path) as saver:
        yield saver
