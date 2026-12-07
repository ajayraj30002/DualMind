"""Create multi-tenant memory engine tables, pgvector HNSW/GIN indexes, and forced RLS.

Revision ID: 001_memory_engine
Revises:
Create Date: 2026-12-06
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.memory.models import Vector

revision = "001_memory_engine"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

    op.create_table(
        "conversations",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("is_incognito", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("title", sa.Text(), server_default=sa.text("'New Chat'"), nullable=True),
        sa.Column("active_leaf_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("active_leaf_ts", sa.DateTime(timezone=True), nullable=True),
        sa.Column("summary_text", sa.Text(), nullable=True),
        sa.Column("summary_up_to_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("summary_token_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("session_metadata", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "conversation_id", name="pk_conversations"),
    )
    op.create_index(
        "idx_conv_recent_chats",
        "conversations",
        ["tenant_id", "user_id", sa.text("updated_at DESC")],
        unique=False,
        postgresql_where=sa.text("is_incognito = false"),
    )

    op.create_table(
        "messages",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "message_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("parent_message_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("parent_created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sibling_index", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("content_blocks", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("plain_text", sa.Text(), nullable=True),
        sa.Column(
            "search_tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', coalesce(plain_text, ''))", persisted=True),
            nullable=True,
        ),
        sa.Column("embedding", Vector(384), nullable=True),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column("routing_meta", postgresql.JSONB(), nullable=True),
        sa.Column("token_usage", postgresql.JSONB(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'completed'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("role IN ('system', 'user', 'assistant', 'tool', 'reasoning')", name="ck_messages_role"),
        sa.CheckConstraint("status IN ('streaming', 'completed', 'cancelled', 'error')", name="ck_messages_status"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "conversation_id"],
            ["conversations.tenant_id", "conversations.conversation_id"],
            name="fk_messages_conversation",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("tenant_id", "message_id", name="pk_messages"),
    )
    op.create_index(
        "idx_messages_branch_tree",
        "messages",
        ["tenant_id", "conversation_id", "parent_message_id", "created_at"],
        unique=False,
    )
    op.create_index("idx_messages_search_tsv", "messages", ["search_tsv"], unique=False, postgresql_using="gin")
    op.create_index(
        "idx_messages_embedding_hnsw",
        "messages",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "user_memory_diary",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("scope_type", sa.Text(), nullable=False),
        sa.Column("scope_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("block_label", sa.Text(), nullable=False),
        sa.Column("block_value", sa.Text(), nullable=False),
        sa.Column("source_origin", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("scope_type IN ('user', 'workspace')", name="ck_diary_scope_type"),
        sa.CheckConstraint(
            "block_label IN ('user_profile', 'response_preferences', 'standing_instructions', 'active_projects')",
            name="ck_diary_block_label",
        ),
        sa.CheckConstraint("char_length(block_value) <= 2500", name="ck_diary_block_len"),
        sa.CheckConstraint("source_origin IN ('user_explicit', 'agent_confirmed')", name="ck_diary_source_origin"),
        sa.PrimaryKeyConstraint(
            "tenant_id", "user_id", "scope_type", "scope_id", "block_label", name="pk_user_memory_diary"
        ),
    )

    op.create_table(
        "user_memory_facts",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "fact_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("entity_key", sa.Text(), nullable=False),
        sa.Column("predicate", sa.Text(), nullable=False),
        sa.Column("fact_value", sa.Text(), nullable=False),
        sa.Column("fact_text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column("importance", sa.Float(), server_default=sa.text("0.5"), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("source_message_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_conversation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("provenance", sa.Text(), nullable=False),
        sa.CheckConstraint("importance >= 0 AND importance <= 1", name="ck_facts_importance"),
        sa.CheckConstraint("provenance IN ('user_turn', 'confirmed_action')", name="ck_facts_provenance"),
        sa.PrimaryKeyConstraint("tenant_id", "fact_id", name="pk_user_memory_facts"),
    )
    op.create_index(
        "idx_facts_active_kv",
        "user_memory_facts",
        ["tenant_id", "user_id", "entity_key", "predicate"],
        unique=False,
        postgresql_where=sa.text("valid_to IS NULL"),
    )
    op.create_index(
        "idx_facts_idempotent_source",
        "user_memory_facts",
        ["tenant_id", "source_message_id", "entity_key", "predicate", "fact_value"],
        unique=True,
    )
    op.create_index(
        "idx_facts_embedding_hnsw",
        "user_memory_facts",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    # Enable & Force Row-Level Security across all 4 personal memory tables
    for tbl in ("conversations", "messages", "user_memory_diary", "user_memory_facts"):
        op.execute(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {tbl}_isolation ON {tbl}")
        op.execute(
            f"""
            CREATE POLICY {tbl}_isolation ON {tbl}
                USING (
                    tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
                    AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
                WITH CHECK (
                    tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
                    AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            """
        )


def downgrade() -> None:
    for tbl in ("user_memory_facts", "user_memory_diary", "messages", "conversations"):
        op.execute(f"DROP POLICY IF EXISTS {tbl}_isolation ON {tbl}")

    op.drop_table("user_memory_facts")
    op.drop_table("user_memory_diary")
    op.drop_table("messages")
    op.drop_table("conversations")
