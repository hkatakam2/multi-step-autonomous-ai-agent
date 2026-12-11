"""Tests for Slice 6: dual-backend checkpointer, config precedence, and /health."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agent import checkpointer as checkpointer_mod
from agent.config import load_config
from api.app import create_app


def test_health_endpoint_ready_with_injected_graph() -> None:
    app = create_app(graph=object())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "ready": True,
        "domain": "retail",
        "checkpoint_backend": "injected",
    }


def test_health_endpoint_unavailable_when_graph_missing() -> None:
    app = create_app(graph=object())
    with TestClient(app) as client:
        app.state.graph = None
        resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "unavailable"
    assert resp.json()["ready"] is False


def test_resolve_checkpoint_backend() -> None:
    assert checkpointer_mod.resolve_checkpoint_backend(None) == "sqlite"
    assert checkpointer_mod.resolve_checkpoint_backend("") == "sqlite"
    assert (
        checkpointer_mod.resolve_checkpoint_backend("postgresql://u:p@host:5432/db")
        == "postgres"
    )
    assert (
        checkpointer_mod.resolve_checkpoint_backend("  POSTGRES://u:p@host:5432/db  ")
        == "postgres"
    )


def test_open_checkpointer_falls_back_to_sqlite(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "state.sqlite"

    async def _run() -> bool:
        async with checkpointer_mod.open_checkpointer(
            checkpoint_db_url=None,
            checkpoint_db_path=db_file,
        ) as saver:
            assert hasattr(saver, "aget_tuple")
        return db_file.exists()

    assert asyncio.run(_run()) is True


def test_open_checkpointer_uses_postgres_when_url_configured(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    class FakePool:
        def __init__(self, **kwargs: Any) -> None:
            captured["pool_kwargs"] = kwargs
            captured["entered"] = False
            captured["exited"] = False

        async def __aenter__(self) -> "FakePool":
            captured["entered"] = True
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            captured["exited"] = True

    class FakePostgresSaver:
        def __init__(self, conn: Any) -> None:
            captured["saver_conn"] = conn
            captured["setup_called"] = False

        async def setup(self) -> None:
            captured["setup_called"] = True

    monkeypatch.setattr(checkpointer_mod, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(checkpointer_mod, "AsyncPostgresSaver", FakePostgresSaver)

    async def _run() -> None:
        async with checkpointer_mod.open_checkpointer(
            checkpoint_db_url="postgresql://agent:agent@postgres:5432/agent_checkpoints",
            checkpoint_db_path=".checkpoints/ignored.sqlite",
        ) as saver:
            assert isinstance(saver, FakePostgresSaver)

    asyncio.run(_run())

    assert captured["pool_kwargs"] == {
        "conninfo": "postgresql://agent:agent@postgres:5432/agent_checkpoints",
        "open": False,
        "kwargs": {"autocommit": True, "prepare_threshold": 0},
    }
    assert captured["entered"] is True
    assert captured["exited"] is True
    assert captured["setup_called"] is True


def test_load_config_reads_checkpoint_url_without_dotenv_override(
    tmp_path: Path, monkeypatch: Any
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_MODEL=from-dotenv\n"
        "CHECKPOINT_DB_URL=postgresql://dotenv:dotenv@localhost:5432/dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_MODEL", "from-env")
    monkeypatch.setenv(
        "CHECKPOINT_DB_URL",
        "postgresql://env:env@postgres:5432/agent_checkpoints",
    )

    cfg = load_config()
    assert cfg.model_name == "from-env"
    assert cfg.checkpoint_db_url == "postgresql://env:env@postgres:5432/agent_checkpoints"
