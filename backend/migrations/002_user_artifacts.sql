-- DualMind Persistent Library Artifacts Table
-- Automatically ensured on demand by library_service._get_artifact_db_engine()

CREATE TABLE IF NOT EXISTS user_artifacts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    format TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    session_id TEXT,
    source_count INTEGER NOT NULL DEFAULT 0,
    preview TEXT NOT NULL DEFAULT '',
    content_md TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    payload_bytes BYTEA
);

CREATE INDEX IF NOT EXISTS idx_user_artifacts_user_created
    ON user_artifacts (user_id, created_at DESC);
