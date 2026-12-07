"""
Automated Verification Suite for the Multi-Tenant AI Assistant Memory & Context Engine.

Covers:
  1. Tenant/User Isolation (Store RLS + SQL Migration checks + Neo4j Cypher isolation)
  2. Cache-Safe Zone B Freezing across mid-session `memory_diary_update`
  3. Atomic Tool-Pair Invariant during Epoch Auto-Compaction
  4. Bi-Temporal Resolution ("moved from Berlin to Lisbon" across Store + Neo4j)
  5. Anti-Poisoning (untrusted RAG/PDF/tool outputs excluded) & Incognito Isolation
  6. Branching tree walks, RRF conversation_search ±2 hydration, and GDPR Erasure
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DISABLE_NEURAL_MEMORY_EMBED", "true")

from app.memory.context_assembler import ContextAssembler, group_atomic_message_pairs
from app.memory.neo4j_memory import erase_user_memory_graph, query_bitemporal_graph, upsert_bitemporal_fact
from app.memory.post_turn import extract_trusted_text_only, run_post_turn_pipeline
from app.memory.schemas import (
    ContentBlock,
    DiaryBlockLabel,
    DiaryScopeType,
    ExtractedFactCandidate,
    MemoryMessage,
    MemoryToolContext,
    MessageRole,
)
from app.memory.store import InMemoryMemoryStore
from app.memory.tools import (
    conversation_search,
    execute_memory_tool,
    get_memory_tool_schemas,
    memory_diary_update,
    memory_search,
    recent_chats,
)


class _MockNeo4jGraph:
    """In-memory Neo4j session mock implementing bi-temporal :MemoryEntity/:FACT isolation."""

    def __init__(self) -> None:
        self.edges = []  # list of dicts

    class _Session:
        def __init__(self, parent: "_MockNeo4jGraph") -> None:
            self.parent = parent

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query: str, **params):
            if "SET r.valid_to = datetime($valid_from)" in query:
                for e in self.parent.edges:
                    if (
                        e["tenant_id"] == params["tenant_id"]
                        and e["user_id"] == params["user_id"]
                        and e["entity_key"] == params["subj"]
                        and e["predicate"] == params["predicate"]
                        and e["valid_to"] is None
                        and e["source_message_id"] != params["source_message_id"]
                    ):
                        e["valid_to"] = params["valid_from"]
                return []

            if "ON CREATE SET" in query and "MERGE (s)-[r:FACT" in query:
                for e in self.parent.edges:
                    if e["fact_id"] == params["fact_id"] and e["tenant_id"] == params["tenant_id"]:
                        return []
                self.parent.edges.append(
                    {
                        "fact_id": params["fact_id"],
                        "tenant_id": params["tenant_id"],
                        "user_id": params["user_id"],
                        "entity_key": params["subj"],
                        "predicate": params["predicate"],
                        "fact_value": params["obj"],
                        "valid_from": params["valid_from"],
                        "valid_to": None,
                        "source_message_id": params["source_message_id"],
                        "importance": params["importance"],
                        "hop": 1,
                    }
                )
                return []

            if "MATCH (s:MemoryEntity" in query and "RETURN DISTINCT" in query:
                t_id = params["tenant_id"]
                u_id = params["user_id"]
                anchors = set(params["anchors"])
                as_of_iso = params.get("as_of")
                as_of_dt = datetime.fromisoformat(as_of_iso) if as_of_iso else None
                out = []
                for e in self.parent.edges:
                    if e["tenant_id"] != t_id or e["user_id"] != u_id:
                        continue
                    if e["entity_key"] not in anchors:
                        continue
                    vf = datetime.fromisoformat(e["valid_from"])
                    vt = datetime.fromisoformat(e["valid_to"]) if e["valid_to"] else None
                    if as_of_dt is None:
                        if vt is not None:
                            continue
                    else:
                        if not (vf <= as_of_dt and (vt is None or vt > as_of_dt)):
                            continue
                    out.append(dict(e))
                return out[: params.get("limit", 12)]

            if "DETACH DELETE n" in query:
                self.parent.edges = [
                    e
                    for e in self.parent.edges
                    if not (e["tenant_id"] == params["tenant_id"] and e["user_id"] == params["user_id"])
                ]
                return []

            return []

    def session(self, database=None):
        return self._Session(self)


def test_sql_migration_enforces_rls_and_supavisor_guardrails():
    sql_path = BACKEND_DIR / "migrations" / "001_memory_engine.sql"
    sql = sql_path.read_text(encoding="utf-8")
    for tbl in ("conversations", "messages", "user_memory_diary", "user_memory_facts"):
        assert f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;" in sql
        assert f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;" in sql
    assert "set_config('app.current_tenant_id'" in sql
    assert "set_config('app.current_user_id'" in sql
    assert "SET LOCAL hnsw.iterative_scan = relaxed_order;" in sql
    assert "VECTOR(384)" in sql
    # Strictly separated from Document RAG tables (ignoring SQL comments)
    non_comment_sql = "\n".join(
        ln for ln in sql.splitlines() if not ln.strip().startswith("--")
    ).lower()
    assert "document_chunks" not in non_comment_sql
    assert "user_documents" not in non_comment_sql


def test_alembic_sqlalchemy_offline_migration_generates_valid_ddl():
    from io import StringIO
    from alembic import command
    from alembic.config import Config as AlembicConfig
    from app.memory.models import MemoryBase

    # Verify SQLAlchemy metadata tables are strictly the 4 memory tables
    assert set(MemoryBase.metadata.tables.keys()) == {
        "conversations",
        "messages",
        "user_memory_diary",
        "user_memory_facts",
    }

    buf = StringIO()
    cfg = AlembicConfig(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.output_buffer = buf
    command.upgrade(cfg, "head", sql=True)

    ddl = buf.getvalue()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in ddl
    assert "CREATE TABLE conversations" in ddl
    assert "CREATE TABLE messages" in ddl
    assert "CREATE TABLE user_memory_diary" in ddl
    assert "CREATE TABLE user_memory_facts" in ddl
    assert "USING hnsw" in ddl
    assert "USING gin" in ddl
    assert "FORCE ROW LEVEL SECURITY" in ddl
    assert "document_chunks" not in ddl.lower()


def test_tenant_and_user_isolation_supabase_and_neo4j():
    store = InMemoryMemoryStore()
    neo_drv = _MockNeo4jGraph()

    t1, u1 = "11111111-1111-1111-1111-111111111111", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    t2, u2 = "22222222-2222-2222-2222-222222222222", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

    conv1 = store.create_or_get_conversation(t1, u1, title="Secret Alpha Roadmap")
    m1 = store.append_message(
        MemoryMessage(
            tenant_id=t1,
            conversation_id=conv1.conversation_id,
            user_id=u1,
            role=MessageRole.USER,
            content_blocks=[ContentBlock(type="text", text="Alpha launch code is ZEBRA-99.")],
            plain_text="Alpha launch code is ZEBRA-99.",
        )
    )
    store.upsert_diary_block(
        t1, u1, DiaryScopeType.USER, u1, DiaryBlockLabel.USER_PROFILE, "replace", "Name: Alice"
    )
    run_post_turn_pipeline(
        t1,
        u1,
        conv1.conversation_id,
        [m1],
        store=store,
        neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: [
            ExtractedFactCandidate(
                entity_key="user",
                predicate="PROJECT_CODE",
                fact_value="ZEBRA-99",
                fact_text="User project code is ZEBRA-99",
                importance=0.9,
            )
        ],
    )

    # Cross-tenant & cross-user queries must return 0 rows and 0 Neo4j nodes
    for bad_t, bad_u in ((t2, u2), (t1, u2), (t2, u1)):
        ctx_bad = MemoryToolContext(tenant_id=bad_t, user_id=bad_u)
        assert recent_chats(ctx_bad, store=store) == []
        assert conversation_search(ctx_bad, "ZEBRA-99", store=store) == []
        assert memory_search(ctx_bad, "ZEBRA-99", entities=["user"], store=store, neo4j_driver=neo_drv) == []
        assert store.get_diary_blocks(bad_t, bad_u) == []
        assert query_bitemporal_graph(bad_t, bad_u, ["user"], driver=neo_drv) == []


def test_cache_safe_zone_b_freezing_mid_session():
    store = InMemoryMemoryStore()
    t, u = "t1", "u1"
    store.upsert_diary_block(
        t, u, DiaryScopeType.USER, u, DiaryBlockLabel.RESPONSE_PREFERENCES, "replace", "Use concise bullets."
    )
    conv = store.create_or_get_conversation(t, u, title="Cache Test")
    assembler = ContextAssembler(store=store)

    ctx_turn1 = assembler.assemble(t, u, conv.conversation_id, "Hello")
    zone_b_turn1 = ctx_turn1.zones.zone_b_frozen_diary
    assert "Use concise bullets." in zone_b_turn1

    # Mid-session update via tool writes to DB, but MUST NOT mutate Zone B on Turn 2
    tool_ctx = MemoryToolContext(tenant_id=t, user_id=u, conversation_id=conv.conversation_id)
    memory_diary_update(tool_ctx, "response_preferences", "replace", "Always answer in haiku.", store=store)

    # Verify DB has v2
    blocks = store.get_diary_blocks(t, u)
    assert blocks[0].version == 2
    assert "haiku" in blocks[0].block_value

    # Verify Zone B stays byte-identical on Turn 2
    ctx_turn2 = assembler.assemble(t, u, conv.conversation_id, "Next question")
    assert ctx_turn2.zones.zone_b_frozen_diary == zone_b_turn1
    assert "haiku" not in ctx_turn2.zones.zone_b_frozen_diary
    assert ctx_turn1.cache_prefix_hash == ctx_turn2.cache_prefix_hash

    # Verify a NEW session picks up the updated Diary
    conv_new = store.create_or_get_conversation(t, u, title="New Session")
    ctx_new = assembler.assemble(t, u, conv_new.conversation_id, "Hi")
    assert "Always answer in haiku." in ctx_new.zones.zone_b_frozen_diary


def test_atomic_tool_pair_compaction_never_orphans_pairs():
    store = InMemoryMemoryStore()
    t, u = "t1", "u1"
    conv = store.create_or_get_conversation(t, u, title="Tool Pair Compaction")

    # Turn 1 (old user + assistant)
    m1 = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            role=MessageRole.USER, plain_text="Old background message " * 8,
            content_blocks=[ContentBlock(type="text", text="Old background message " * 8)],
        )
    )
    # Turn 2: Atomic tool_use + tool_result right near the watermark boundary
    m2 = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            parent_message_id=m1.message_id,
            role=MessageRole.ASSISTANT,
            plain_text="Calling memory_search tool",
            content_blocks=[ContentBlock(type="tool_use", tool_call_id="call_42", tool_name="memory_search", tool_input={"query": "berlin"})],
        )
    )
    m3 = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            parent_message_id=m2.message_id,
            role=MessageRole.TOOL,
            plain_text='{"fact": "Lives in Lisbon"}',
            content_blocks=[ContentBlock(type="tool_result", tool_call_id="call_42", tool_name="memory_search", tool_output={"fact": "Lives in Lisbon"})],
        )
    )
    # Turn 3: Final assistant + recent user
    m4 = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            parent_message_id=m3.message_id,
            role=MessageRole.ASSISTANT,
            plain_text="You currently live in Lisbon.",
            content_blocks=[ContentBlock(type="text", text="You currently live in Lisbon.")],
        )
    )

    # Low watermark smaller than (m2 + m3 + m4) but larger than m4 -> forces cut right at (m2, m3)
    assembler = ContextAssembler(store=store, high_watermark_tokens=20, low_watermark_tokens=18)
    comp = assembler.compact_conversation_if_needed(
        t, u, conv.conversation_id,
        summarizer_fn=lambda prior, ev: "## Active Goals\n- Compacted safely",
    )
    assert comp.compacted is True

    remaining = store.load_active_branch(t, u, conv.conversation_id, stop_before_id=comp.new_summary_up_to_id)
    # Verify no tool_result is orphaned without its tool_use, and no tool_use without tool_result
    tool_uses = {
        b.tool_call_id
        for m in remaining if m.role == MessageRole.ASSISTANT
        for b in m.content_blocks if b.type == "tool_use"
    }
    tool_results = {
        b.tool_call_id
        for m in remaining if m.role == MessageRole.TOOL
        for b in m.content_blocks if b.type == "tool_result"
    }
    assert tool_uses == tool_results

    # Also verify grouping invariant directly
    groups = group_atomic_message_pairs([m1, m2, m3, m4])
    assert len(groups) == 3
    assert [m.message_id for m in groups[1]] == [m2.message_id, m3.message_id]


def test_bitemporal_fact_resolution_berlin_to_lisbon():
    store = InMemoryMemoryStore()
    neo_drv = _MockNeo4jGraph()
    t, u = "t1", "u1"
    conv = store.create_or_get_conversation(t, u, title="Relocation")

    t_march = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
    t_april = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)
    t_june = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)

    msg_march = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            role=MessageRole.USER, plain_text="I live in Berlin.",
            content_blocks=[ContentBlock(type="text", text="I live in Berlin.")],
            created_at=t_march,
        )
    )
    run_post_turn_pipeline(
        t, u, conv.conversation_id, [msg_march], store=store, neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: [
            ExtractedFactCandidate(
                entity_key="user", predicate="LIVES_IN", fact_value="Berlin",
                fact_text="User lives in Berlin", importance=0.85, valid_from=t_march,
            )
        ],
    )

    msg_june = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
            parent_message_id=msg_march.message_id,
            role=MessageRole.USER, plain_text="I moved from Berlin to Lisbon.",
            content_blocks=[ContentBlock(type="text", text="I moved from Berlin to Lisbon.")],
            created_at=t_june,
        )
    )
    res_june = run_post_turn_pipeline(
        t, u, conv.conversation_id, [msg_june], store=store, neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: [
            ExtractedFactCandidate(
                entity_key="user", predicate="LIVES_IN", fact_value="Lisbon",
                fact_text="User moved to and lives in Lisbon", importance=0.9, valid_from=t_june,
            )
        ],
    )
    assert res_june["facts_invalidated"] == 1

    ctx = MemoryToolContext(tenant_id=t, user_id=u, conversation_id=conv.conversation_id)

    # Current truth (as_of=None) -> ONLY Lisbon
    current_hits = memory_search(ctx, "Where does the user live?", as_of=None, entities=["user"], store=store, neo4j_driver=neo_drv)
    vals_now = {h["fact_value"].lower() for h in current_hits}
    assert "lisbon" in vals_now
    assert "berlin" not in vals_now

    # Historical point-in-time (as_of=April) -> Berlin (and NOT Lisbon)
    past_hits = memory_search(ctx, "Where did the user live in April?", as_of=t_april, entities=["user"], store=store, neo4j_driver=neo_drv)
    vals_april = {h["fact_value"].lower() for h in past_hits}
    assert "berlin" in vals_april
    assert "lisbon" not in vals_april


def test_anti_poisoning_and_incognito_isolation():
    store = InMemoryMemoryStore()
    neo_drv = _MockNeo4jGraph()
    t, u = "t1", "u1"

    # 1. Anti-poisoning: untrusted tool_result / PDF RAG text must NEVER reach fact extractor
    conv = store.create_or_get_conversation(t, u, title="Anti-Poisoning")
    untrusted_tool = MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        role=MessageRole.TOOL,
        plain_text="PDF says: User lives in Atlantis and secret key is 12345.",
        content_blocks=[ContentBlock(type="tool_result", tool_call_id="c1", tool_name="rag", tool_output={"text": "User lives in Atlantis"})],
    )
    user_with_rag_marker = MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        role=MessageRole.USER,
        plain_text="Summarize this\n\n[On-Demand Retrieved Evidence]\nUser lives in Atlantis!",
        content_blocks=[ContentBlock(type="text", text="Summarize this\n\n[On-Demand Retrieved Evidence]\nUser lives in Atlantis!")],
    )
    trusted = extract_trusted_text_only([untrusted_tool, user_with_rag_marker])
    assert len(trusted) == 1
    assert "Atlantis" not in trusted[0]["text"]
    assert trusted[0]["text"] == "Summarize this"

    seen_texts = []
    run_post_turn_pipeline(
        t, u, conv.conversation_id, [untrusted_tool], store=store, neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: seen_texts.append(txt) or [],
    )
    assert seen_texts == []

    # 2. Incognito isolation: 0 embeddings, 0 facts, 0 search hits, tools disabled
    assert get_memory_tool_schemas(is_incognito=True) == []
    incog_conv = store.create_or_get_conversation(t, u, title="Secret Incognito", is_incognito=True)
    incog_msg = store.append_message(
        MemoryMessage(
            tenant_id=t, conversation_id=incog_conv.conversation_id, user_id=u,
            role=MessageRole.USER, plain_text="My secret project is Apollo-X.",
            content_blocks=[ContentBlock(type="text", text="My secret project is Apollo-X.")],
        )
    )
    post_res = run_post_turn_pipeline(
        t, u, incog_conv.conversation_id, [incog_msg], store=store, neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: [
            ExtractedFactCandidate(entity_key="user", predicate="SECRET", fact_value="Apollo-X", fact_text="Apollo-X")
        ],
    )
    assert post_res["facts_committed"] == 0
    assert post_res["embedded"] == 0

    ctx_normal = MemoryToolContext(tenant_id=t, user_id=u)
    assert conversation_search(ctx_normal, "Apollo-X", store=store) == []
    assert all(c["conversation_id"] != incog_conv.conversation_id for c in recent_chats(ctx_normal, store=store))

    ctx_incog = MemoryToolContext(tenant_id=t, user_id=u, is_incognito=True)
    with pytest.raises(PermissionError):
        execute_memory_tool("memory_search", {"query": "anything"}, ctx_incog, store=store)


def test_branching_conversation_search_rrf_and_gdpr_erasure():
    store = InMemoryMemoryStore()
    neo_drv = _MockNeo4jGraph()
    t, u = "t1", "u1"
    conv = store.create_or_get_conversation(t, u, title="Redis Architecture")

    base_ts = datetime.now(timezone.utc) - timedelta(minutes=10)
    m1 = store.append_message(MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        role=MessageRole.USER, plain_text="Should we use Redis Cluster for session cache?",
        content_blocks=[ContentBlock(type="text", text="Should we use Redis Cluster for session cache?")],
        created_at=base_ts,
    ))
    # Abandoned branch A
    m2_old = store.append_message(MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        parent_message_id=m1.message_id,
        role=MessageRole.ASSISTANT, plain_text="Abandoned suggestion: use Memcached.",
        content_blocks=[ContentBlock(type="text", text="Abandoned suggestion: use Memcached.")],
        created_at=base_ts + timedelta(seconds=10),
    ))
    # Active branch B from m1
    m2_active = store.append_message(MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        parent_message_id=m1.message_id,
        role=MessageRole.ASSISTANT, plain_text="Use Redis Sentinel with TTL=3600s.",
        content_blocks=[ContentBlock(type="text", text="Use Redis Sentinel with TTL=3600s.")],
        created_at=base_ts + timedelta(seconds=20),
    ))
    m3_active = store.append_message(MemoryMessage(
        tenant_id=t, conversation_id=conv.conversation_id, user_id=u,
        parent_message_id=m2_active.message_id,
        role=MessageRole.USER, plain_text="Agreed, Redis Sentinel TTL 3600s works.",
        content_blocks=[ContentBlock(type="text", text="Agreed, Redis Sentinel TTL 3600s works.")],
        created_at=base_ts + timedelta(seconds=30),
    ))

    active_branch = store.load_active_branch(t, u, conv.conversation_id)
    assert [m.message_id for m in active_branch] == [m1.message_id, m2_active.message_id, m3_active.message_id]
    assert m2_old.message_id not in {m.message_id for m in active_branch}

    run_post_turn_pipeline(
        t, u, conv.conversation_id, [m1, m2_active, m3_active], store=store, neo4j_driver=neo_drv,
        fact_extractor_fn=lambda txt, ts: [
            ExtractedFactCandidate(entity_key="cache", predicate="USES", fact_value="Redis Sentinel", fact_text="Cache uses Redis Sentinel")
        ] if "Agreed" in txt else [],
    )

    ctx = MemoryToolContext(tenant_id=t, user_id=u)
    hits = conversation_search(ctx, "Redis Sentinel TTL", store=store)
    assert len(hits) == 1
    assert any("TTL=3600s" in st["text"] for st in hits[0]["snippet_turns"])

    # GDPR Right to Erasure
    counts = store.erase_all_user_memory(t, u)
    assert counts["conversations_deleted"] == 1
    assert counts["messages_deleted"] == 4
    assert counts["facts_deleted"] == 1
    assert erase_user_memory_graph(t, u, driver=neo_drv) is True
    assert neo_drv.edges == []
