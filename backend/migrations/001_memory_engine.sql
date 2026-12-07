-- ============================================================================
-- DualMind Multi-Tenant AI Assistant Memory & Context Engine Migration
-- PostgreSQL 16+ / Supabase + pgvector
-- Strictly isolated from Document/PDF RAG tables (document_chunks, user_documents).
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. CONVERSATIONS
CREATE TABLE IF NOT EXISTS conversations (
    tenant_id UUID NOT NULL,
    conversation_id UUID NOT NULL DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    workspace_id UUID,
    is_incognito BOOLEAN NOT NULL DEFAULT false,
    title TEXT DEFAULT 'New Chat',
    active_leaf_id UUID,
    active_leaf_ts TIMESTAMPTZ,
    summary_text TEXT,
    summary_up_to_id UUID,
    summary_token_count INT NOT NULL DEFAULT 0,
    session_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_id)
);

CREATE INDEX IF NOT EXISTS idx_conv_recent_chats
    ON conversations (tenant_id, user_id, updated_at DESC)
    WHERE is_incognito = false;

-- 2. MESSAGES (Append-Only Branching Tree)
-- Note: For ultra-high-volume deployments managed by pg_partman, convert to
-- PARTITION BY RANGE (created_at) with PRIMARY KEY (tenant_id, created_at, message_id).
CREATE TABLE IF NOT EXISTS messages (
    tenant_id UUID NOT NULL,
    message_id UUID NOT NULL DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL,
    user_id UUID NOT NULL,
    parent_message_id UUID,
    parent_created_at TIMESTAMPTZ,
    sibling_index SMALLINT NOT NULL DEFAULT 0,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool', 'reasoning')),
    content_blocks JSONB NOT NULL DEFAULT '[]'::jsonb,
    plain_text TEXT,
    search_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(plain_text, ''))) STORED,
    embedding VECTOR(384),
    token_count INT,
    routing_meta JSONB,
    token_usage JSONB,
    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('streaming', 'completed', 'cancelled', 'error')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, message_id),
    FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES conversations (tenant_id, conversation_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_branch_tree
    ON messages (tenant_id, conversation_id, parent_message_id, created_at);

CREATE INDEX IF NOT EXISTS idx_messages_search_tsv
    ON messages USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_messages_embedding_hnsw
    ON messages USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 3. USER MEMORY DIARY (Always-On Pinned Core Memory)
CREATE TABLE IF NOT EXISTS user_memory_diary (
    tenant_id UUID NOT NULL,
    user_id UUID NOT NULL,
    scope_type TEXT NOT NULL CHECK (scope_type IN ('user', 'workspace')),
    scope_id UUID NOT NULL,
    block_label TEXT NOT NULL CHECK (block_label IN (
        'user_profile',
        'response_preferences',
        'standing_instructions',
        'active_projects'
    )),
    block_value TEXT NOT NULL CHECK (char_length(block_value) <= 2500),
    source_origin TEXT NOT NULL CHECK (source_origin IN ('user_explicit', 'agent_confirmed')),
    version INT NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, user_id, scope_type, scope_id, block_label)
);

-- 4. USER MEMORY FACTS (Exact KV + pgvector Bi-Temporal Fact Store)
CREATE TABLE IF NOT EXISTS user_memory_facts (
    tenant_id UUID NOT NULL,
    fact_id UUID NOT NULL DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    entity_key TEXT NOT NULL,
    predicate TEXT NOT NULL,
    fact_value TEXT NOT NULL,
    fact_text TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    valid_from TIMESTAMPTZ NOT NULL DEFAULT now(),
    valid_to TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_message_id UUID NOT NULL,
    source_conversation_id UUID NOT NULL,
    provenance TEXT NOT NULL CHECK (provenance IN ('user_turn', 'confirmed_action')),
    PRIMARY KEY (tenant_id, fact_id)
);

CREATE INDEX IF NOT EXISTS idx_facts_active_kv
    ON user_memory_facts (tenant_id, user_id, entity_key, predicate)
    WHERE valid_to IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_idempotent_source
    ON user_memory_facts (tenant_id, source_message_id, entity_key, predicate, fact_value);

CREATE INDEX IF NOT EXISTS idx_facts_embedding_hnsw
    ON user_memory_facts USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ============================================================================
-- FORCED ROW-LEVEL SECURITY (Tenant + User Isolation)
-- ============================================================================

ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversations FORCE ROW LEVEL SECURITY;

ALTER TABLE messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE messages FORCE ROW LEVEL SECURITY;

ALTER TABLE user_memory_diary ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_memory_diary FORCE ROW LEVEL SECURITY;

ALTER TABLE user_memory_facts ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_memory_facts FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS conversations_isolation ON conversations;
CREATE POLICY conversations_isolation ON conversations
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    );

DROP POLICY IF EXISTS messages_isolation ON messages;
CREATE POLICY messages_isolation ON messages
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    );

DROP POLICY IF EXISTS diary_isolation ON user_memory_diary;
CREATE POLICY diary_isolation ON user_memory_diary
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    );

DROP POLICY IF EXISTS facts_isolation ON user_memory_facts;
CREATE POLICY facts_isolation ON user_memory_facts
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
    );

-- ============================================================================
-- TRANSACTION-SAFE SUPAVISOR RPC HELPERS
-- Every RPC sets transaction-local tenant/user context + HNSW iterative scan.
-- ============================================================================

CREATE OR REPLACE FUNCTION rpc_load_active_branch(
    p_tenant_id UUID,
    p_user_id UUID,
    p_conversation_id UUID,
    p_leaf_id UUID,
    p_stop_before_id UUID DEFAULT NULL
)
RETURNS TABLE (
    message_id UUID,
    parent_message_id UUID,
    sibling_index SMALLINT,
    role TEXT,
    content_blocks JSONB,
    plain_text TEXT,
    token_count INT,
    status TEXT,
    created_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
BEGIN
    PERFORM set_config('app.current_tenant_id', p_tenant_id::text, true);
    PERFORM set_config('app.current_user_id', p_user_id::text, true);

    RETURN QUERY
    WITH RECURSIVE branch AS (
        SELECT
            m.message_id,
            m.parent_message_id,
            m.sibling_index,
            m.role,
            m.content_blocks,
            m.plain_text,
            m.token_count,
            m.status,
            m.created_at,
            0 AS depth
        FROM messages m
        WHERE m.tenant_id = p_tenant_id
          AND m.user_id = p_user_id
          AND m.conversation_id = p_conversation_id
          AND m.message_id = p_leaf_id
          AND (p_stop_before_id IS NULL OR m.message_id <> p_stop_before_id)

        UNION ALL

        SELECT
            parent.message_id,
            parent.parent_message_id,
            parent.sibling_index,
            parent.role,
            parent.content_blocks,
            parent.plain_text,
            parent.token_count,
            parent.status,
            parent.created_at,
            b.depth + 1
        FROM messages parent
        JOIN branch b ON parent.message_id = b.parent_message_id
        WHERE parent.tenant_id = p_tenant_id
          AND parent.user_id = p_user_id
          AND parent.conversation_id = p_conversation_id
          AND (p_stop_before_id IS NULL OR parent.message_id <> p_stop_before_id)
          AND b.depth < 500
    )
    SELECT
        b.message_id,
        b.parent_message_id,
        b.sibling_index,
        b.role,
        b.content_blocks,
        b.plain_text,
        b.token_count,
        b.status,
        b.created_at
    FROM branch b
    ORDER BY b.depth DESC;
END;
$$;

CREATE OR REPLACE FUNCTION rpc_conversation_search_fts(
    p_tenant_id UUID,
    p_user_id UUID,
    p_query TEXT,
    p_workspace_id UUID DEFAULT NULL,
    p_date_from TIMESTAMPTZ DEFAULT NULL,
    p_date_to TIMESTAMPTZ DEFAULT NULL,
    p_limit INT DEFAULT 25
)
RETURNS TABLE (
    message_id UUID,
    conversation_id UUID,
    role TEXT,
    plain_text TEXT,
    created_at TIMESTAMPTZ,
    rank REAL
)
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
BEGIN
    PERFORM set_config('app.current_tenant_id', p_tenant_id::text, true);
    PERFORM set_config('app.current_user_id', p_user_id::text, true);

    RETURN QUERY
    SELECT
        m.message_id,
        m.conversation_id,
        m.role,
        m.plain_text,
        m.created_at,
        ts_rank_cd(m.search_tsv, websearch_to_tsquery('english', p_query)) AS rank
    FROM messages m
    JOIN conversations c
      ON c.tenant_id = m.tenant_id AND c.conversation_id = m.conversation_id
    WHERE m.tenant_id = p_tenant_id
      AND m.user_id = p_user_id
      AND c.is_incognito = false
      AND (p_workspace_id IS NULL OR c.workspace_id = p_workspace_id)
      AND (p_date_from IS NULL OR m.created_at >= p_date_from)
      AND (p_date_to IS NULL OR m.created_at <= p_date_to)
      AND m.search_tsv @@ websearch_to_tsquery('english', p_query)
    ORDER BY rank DESC, m.created_at DESC
    LIMIT p_limit;
END;
$$;

CREATE OR REPLACE FUNCTION rpc_conversation_search_vec(
    p_tenant_id UUID,
    p_user_id UUID,
    p_query_embedding VECTOR(384),
    p_workspace_id UUID DEFAULT NULL,
    p_date_from TIMESTAMPTZ DEFAULT NULL,
    p_date_to TIMESTAMPTZ DEFAULT NULL,
    p_limit INT DEFAULT 25
)
RETURNS TABLE (
    message_id UUID,
    conversation_id UUID,
    role TEXT,
    plain_text TEXT,
    created_at TIMESTAMPTZ,
    similarity FLOAT
)
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
BEGIN
    PERFORM set_config('app.current_tenant_id', p_tenant_id::text, true);
    PERFORM set_config('app.current_user_id', p_user_id::text, true);
    SET LOCAL hnsw.iterative_scan = relaxed_order;

    RETURN QUERY
    SELECT
        m.message_id,
        m.conversation_id,
        m.role,
        m.plain_text,
        m.created_at,
        1 - (m.embedding <=> p_query_embedding) AS similarity
    FROM messages m
    JOIN conversations c
      ON c.tenant_id = m.tenant_id AND c.conversation_id = m.conversation_id
    WHERE m.tenant_id = p_tenant_id
      AND m.user_id = p_user_id
      AND c.is_incognito = false
      AND m.embedding IS NOT NULL
      AND (p_workspace_id IS NULL OR c.workspace_id = p_workspace_id)
      AND (p_date_from IS NULL OR m.created_at >= p_date_from)
      AND (p_date_to IS NULL OR m.created_at <= p_date_to)
    ORDER BY m.embedding <=> p_query_embedding
    LIMIT p_limit;
END;
$$;

CREATE OR REPLACE FUNCTION rpc_memory_search_vec(
    p_tenant_id UUID,
    p_user_id UUID,
    p_query_embedding VECTOR(384),
    p_as_of TIMESTAMPTZ DEFAULT NULL,
    p_limit INT DEFAULT 20
)
RETURNS TABLE (
    fact_id UUID,
    entity_key TEXT,
    predicate TEXT,
    fact_value TEXT,
    fact_text TEXT,
    importance REAL,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    source_message_id UUID,
    source_conversation_id UUID,
    similarity FLOAT
)
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
BEGIN
    PERFORM set_config('app.current_tenant_id', p_tenant_id::text, true);
    PERFORM set_config('app.current_user_id', p_user_id::text, true);
    SET LOCAL hnsw.iterative_scan = relaxed_order;

    RETURN QUERY
    SELECT
        f.fact_id,
        f.entity_key,
        f.predicate,
        f.fact_value,
        f.fact_text,
        f.importance,
        f.valid_from,
        f.valid_to,
        f.source_message_id,
        f.source_conversation_id,
        1 - (f.embedding <=> p_query_embedding) AS similarity
    FROM user_memory_facts f
    WHERE f.tenant_id = p_tenant_id
      AND f.user_id = p_user_id
      AND (
          (p_as_of IS NULL AND f.valid_to IS NULL)
          OR (p_as_of IS NOT NULL AND f.valid_from <= p_as_of AND (f.valid_to IS NULL OR f.valid_to > p_as_of))
      )
    ORDER BY f.embedding <=> p_query_embedding
    LIMIT p_limit;
END;
$$;
