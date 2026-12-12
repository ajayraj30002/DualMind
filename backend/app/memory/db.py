"""
SQLAlchemy Engine & Supavisor-Safe Transaction Context Helpers for Supabase PostgreSQL.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker


def normalize_sqlalchemy_url(db_url: str) -> str:
    """Normalize Postgres URI to SQLAlchemy 2.0 + psycopg v3 dialect."""
    url = (db_url or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def build_supabase_engine(db_url: str) -> Engine:
    """
    Create a SQLAlchemy Engine tuned for Supabase:
      - Supavisor transaction pooler (port 6543): disables psycopg prepared statements
        (`prepare_threshold: None`) to prevent DuplicatePreparedStatement errors.
    """
    sa_url = normalize_sqlalchemy_url(db_url)
    connect_args: Dict[str, Any] = {"connect_timeout": 5}
    if ":6543" in sa_url or "pooler.supabase.com" in sa_url:
        connect_args["prepare_threshold"] = None

    return create_engine(
        sa_url,
        pool_pre_ping=False,
        pool_recycle=180,
        pool_size=5,
        max_overflow=5,
        connect_args=connect_args,
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, class_=Session)


@contextmanager
def tx_context_session(
    session_factory: sessionmaker[Session],
    tenant_id: str,
    user_id: str,
    *,
    hnsw_iterative: bool = False,
) -> Iterator[Session]:
    """
    Open a SQLAlchemy transaction with transaction-local Supabase RLS context
    and optional `pgvector` HNSW iterative scan enabled.
    """
    with session_factory() as session:
        with session.begin():
            session.execute(
                text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                {"tid": str(tenant_id)},
            )
            session.execute(
                text("SELECT set_config('app.current_user_id', :uid, true)"),
                {"uid": str(user_id)},
            )
            if hnsw_iterative:
                session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            yield session


def run_alembic_migrations(db_url: Optional[str] = None) -> None:
    """Programmatically run `alembic upgrade head` against Supabase Postgres."""
    from alembic import command
    from alembic.config import Config as AlembicConfig

    backend_dir = Path(__file__).resolve().parents[2]
    ini_path = backend_dir / "alembic.ini"
    cfg = AlembicConfig(str(ini_path))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    if db_url:
        cfg.set_main_option("sqlalchemy.url", normalize_sqlalchemy_url(db_url))
    command.upgrade(cfg, "head")
