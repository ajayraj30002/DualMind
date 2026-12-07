"""
SQLAlchemy 2.0 ORM Models for DualMind's Multi-Tenant Memory & Context Engine.

Strictly isolated from Document/PDF RAG tables (`document_chunks`, `user_documents`).
Designed for Supabase (PostgreSQL 16+ + pgvector) and Alembic migrations.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    PrimaryKeyConstraint,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import UserDefinedType

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover - fallback when pgvector wheel is absent in minimal CI

    class Vector(UserDefinedType):  # type: ignore[no-redef]
        cache_ok = True

        def __init__(self, dim: int = 384) -> None:
            self.dim = dim

        def get_col_spec(self, **kw: Any) -> str:
            return f"VECTOR({self.dim})"

        class comparator_factory(UserDefinedType.Comparator):
            def cosine_distance(self, other: Any) -> Any:
                return self.op("<=>", return_type=Float)(other)


class MemoryBase(DeclarativeBase):
    """Dedicated SQLAlchemy metadata for Personal Memory (separate from Document RAG)."""


class ConversationORM(MemoryBase):
    __tablename__ = "conversations"

    tenant_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), nullable=False, default=uuid4, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    workspace_id: Mapped[Optional[UUID]] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    is_incognito: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="New Chat", server_default=text("'New Chat'"))
    active_leaf_id: Mapped[Optional[UUID]] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    active_leaf_ts: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    summary_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_up_to_id: Mapped[Optional[UUID]] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    summary_token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    session_metadata: Mapped[Dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "conversation_id", name="pk_conversations"),
        Index(
            "idx_conv_recent_chats",
            "tenant_id",
            "user_id",
            text("updated_at DESC"),
            postgresql_where=text("is_incognito = false"),
        ),
    )


class MessageORM(MemoryBase):
    __tablename__ = "messages"

    tenant_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), nullable=False, default=uuid4, server_default=text("gen_random_uuid()")
    )
    conversation_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    user_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    parent_message_id: Mapped[Optional[UUID]] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    parent_created_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    sibling_index: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0, server_default=text("0"))
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content_blocks: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    plain_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    search_tsv: Mapped[Optional[Any]] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(plain_text, ''))", persisted=True),
        nullable=True,
    )
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(384), nullable=True)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    routing_meta: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    token_usage: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="completed", server_default=text("'completed'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "message_id", name="pk_messages"),
        ForeignKeyConstraint(
            ["tenant_id", "conversation_id"],
            ["conversations.tenant_id", "conversations.conversation_id"],
            ondelete="CASCADE",
            name="fk_messages_conversation",
        ),
        CheckConstraint("role IN ('system', 'user', 'assistant', 'tool', 'reasoning')", name="ck_messages_role"),
        CheckConstraint("status IN ('streaming', 'completed', 'cancelled', 'error')", name="ck_messages_status"),
        Index(
            "idx_messages_branch_tree",
            "tenant_id",
            "conversation_id",
            "parent_message_id",
            "created_at",
        ),
        Index("idx_messages_search_tsv", "search_tsv", postgresql_using="gin"),
        Index(
            "idx_messages_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class UserMemoryDiaryORM(MemoryBase):
    __tablename__ = "user_memory_diary"

    tenant_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    user_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    scope_type: Mapped[str] = mapped_column(Text, nullable=False)
    scope_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    block_label: Mapped[str] = mapped_column(Text, nullable=False)
    block_value: Mapped[str] = mapped_column(Text, nullable=False)
    source_origin: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default=text("1"))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint(
            "tenant_id", "user_id", "scope_type", "scope_id", "block_label", name="pk_user_memory_diary"
        ),
        CheckConstraint("scope_type IN ('user', 'workspace')", name="ck_diary_scope_type"),
        CheckConstraint(
            "block_label IN ('user_profile', 'response_preferences', 'standing_instructions', 'active_projects')",
            name="ck_diary_block_label",
        ),
        CheckConstraint("char_length(block_value) <= 2500", name="ck_diary_block_len"),
        CheckConstraint("source_origin IN ('user_explicit', 'agent_confirmed')", name="ck_diary_source_origin"),
    )


class UserMemoryFactORM(MemoryBase):
    __tablename__ = "user_memory_facts"

    tenant_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    fact_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), nullable=False, default=uuid4, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    entity_key: Mapped[str] = mapped_column(Text, nullable=False)
    predicate: Mapped[str] = mapped_column(Text, nullable=False)
    fact_value: Mapped[str] = mapped_column(Text, nullable=False)
    fact_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[List[float]] = mapped_column(Vector(384), nullable=False)
    importance: Mapped[float] = mapped_column(Float, nullable=False, default=0.5, server_default=text("0.5"))
    valid_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    valid_to: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    source_message_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    source_conversation_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    provenance: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "fact_id", name="pk_user_memory_facts"),
        CheckConstraint("importance >= 0 AND importance <= 1", name="ck_facts_importance"),
        CheckConstraint("provenance IN ('user_turn', 'confirmed_action')", name="ck_facts_provenance"),
        Index(
            "idx_facts_active_kv",
            "tenant_id",
            "user_id",
            "entity_key",
            "predicate",
            postgresql_where=text("valid_to IS NULL"),
        ),
        Index(
            "idx_facts_idempotent_source",
            "tenant_id",
            "source_message_id",
            "entity_key",
            "predicate",
            "fact_value",
            unique=True,
        ),
        Index(
            "idx_facts_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
