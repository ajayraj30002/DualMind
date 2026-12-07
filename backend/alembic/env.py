"""Alembic environment configured for DualMind SQLAlchemy models + Supabase Postgres."""
from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Config
from app.memory.db import normalize_sqlalchemy_url
from app.memory.models import MemoryBase

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = MemoryBase.metadata


def _get_migration_url() -> str:
    raw = (
        config.get_main_option("sqlalchemy.url")
        or os.getenv("SUPABASE_MIGRATION_URL")
        or Config.SUPABASE_DB_URL
        or os.getenv("SUPABASE_DB_URL")
        or ""
    )
    return normalize_sqlalchemy_url(raw) if raw else "postgresql+psycopg://localhost:5432/postgres"


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emits SQL DDL without connecting)."""
    url = _get_migration_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode against Supabase Postgres."""
    cfg_section = config.get_section(config.config_ini_section, {})
    url = _get_migration_url()
    cfg_section["sqlalchemy.url"] = url

    connect_args = {}
    if ":6543" in url or "pooler.supabase.com" in url:
        connect_args["prepare_threshold"] = None

    connectable = engine_from_config(
        cfg_section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
