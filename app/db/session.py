"""Engine and session factory. DB location: TRIAGEKIT_DB_URL, else data/triagekit.sqlite."""

from __future__ import annotations

import os

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base
from app.paths import ROOT

DEFAULT_DB_PATH = ROOT / "data" / "triagekit.sqlite"


def get_engine(url: str | None = None) -> Engine:
    url = url or os.getenv("TRIAGEKIT_DB_URL")
    if url is None:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
    if url in ("sqlite://", "sqlite:///:memory:"):
        # One in-memory DB on a single shared connection: visible from any thread, but not
        # safe for concurrent use. Tests that run the background worker use a file DB.
        engine = create_engine(
            url, connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
    else:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        engine = create_engine(url, connect_args=connect_args)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _sqlite_pragmas)
    Base.metadata.create_all(engine)
    return engine


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA journal_mode=WAL")  # API reads while the worker writes
    cur.close()


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)
