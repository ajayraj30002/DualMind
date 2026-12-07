"""
On-Demand Memory Tools (Server-Side Tenant/User Enforced).

Tools exposed to the LLM agent (when `is_incognito = false`):
  1. conversation_search(query, workspace_id?, date_from?, date_to?, limit=5)
  2. recent_chats(days_back=7, limit=10, workspace_id?)
  3. memory_search(query, as_of?, entities?, limit=8)
  4. memory_diary_update(block_label, action, content)

`tenant_id` and `user_id` are NEVER exposed as LLM tool parameters; both are injected
server-side from the authenticated `MemoryToolContext`.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .embeddings import count_tokens, embed_memory_text
from .neo4j_memory import query_bitemporal_graph
from .schemas import (
    ConversationSearchHit,
    DiaryBlockLabel,
    DiaryScopeType,
    MemorySearchHit,
    MemoryToolContext,
)
from .store import MemoryStoreProtocol, get_memory_store

_RAW_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "conversation_search",
        "description": "Search past non-incognito user conversations by hybrid keyword + semantic similarity and return surrounding turn snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "date_from": {"type": "string", "description": "Optional ISO-8601 start timestamp filter."},
                "date_to": {"type": "string", "description": "Optional ISO-8601 end timestamp filter."},
                "limit": {"type": "integer", "description": "Max conversation snippets to return (default 5)."},
                "query": {"type": "string", "description": "Search query for past conversation messages."},
                "workspace_id": {"type": "string", "description": "Optional workspace UUID filter."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_diary_update",
        "description": "Update a pinned Always-On Memory Diary block when the user explicitly asks to remember, change, or forget a standing rule or preference.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["replace", "append"], "description": "Replace or append to the block."},
                "block_label": {
                    "type": "string",
                    "enum": ["user_profile", "response_preferences", "standing_instructions", "active_projects"],
                    "description": "Target Memory Diary block.",
                },
                "content": {"type": "string", "description": "Updated block content (max 2500 chars)."},
            },
            "required": ["block_label", "action", "content"],
        },
    },
    {
        "name": "memory_search",
        "description": "Search personal facts, preferences, roles, project states, and bi-temporal history across vector, KV, and Neo4j user graph.",
        "parameters": {
            "type": "object",
            "properties": {
                "as_of": {"type": "string", "description": "Optional ISO-8601 date for historical point-in-time queries (e.g., '2026-03-15T00:00:00Z')."},
                "entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional entity keys to anchor graph/KV lookup.",
                },
                "limit": {"type": "integer", "description": "Max facts to return (default 8)."},
                "query": {"type": "string", "description": "Personal memory search query."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "recent_chats",
        "description": "List recent non-incognito conversations with titles, timestamps, and rolling summary excerpts.",
        "parameters": {
            "type": "object",
            "properties": {
                "days_back": {"type": "integer", "description": "Lookback window in days (default 7)."},
                "limit": {"type": "integer", "description": "Max conversations to return (default 10)."},
                "workspace_id": {"type": "string", "description": "Optional workspace UUID filter."},
            },
            "required": [],
        },
    },
]


def _canonical_sorted(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonical_sorted(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_canonical_sorted(x) for x in obj]
    return obj


def get_memory_tool_schemas(is_incognito: bool = False) -> List[Dict[str, Any]]:
    """Return lexicographically sorted tool schemas (empty when incognito)."""
    if is_incognito:
        return []
    return [_canonical_sorted(d) for d in sorted(_RAW_TOOL_DEFINITIONS, key=lambda d: d["name"])]


def _parse_dt(val: Optional[Any]) -> Optional[datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def conversation_search(
    ctx: MemoryToolContext,
    query: str,
    workspace_id: Optional[str] = None,
    date_from: Optional[Any] = None,
    date_to: Optional[Any] = None,
    limit: int = 5,
    store: Optional[MemoryStoreProtocol] = None,
    max_tokens: int = 1600,
) -> List[Dict[str, Any]]:
    """
    Parallel FTS (top-25) + pgvector semantic (top-25), RRF (k=60) fusion,
    and ±2 neighbor hydration coalesced per conversation.
    """
    if ctx.is_incognito:
        return []
    mem = store or get_memory_store()
    dt_from = _parse_dt(date_from)
    dt_to = _parse_dt(date_to)
    q_emb = embed_memory_text(query)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fts_fut = pool.submit(
            mem.search_messages_fts,
            ctx.tenant_id,
            ctx.user_id,
            query,
            workspace_id,
            dt_from,
            dt_to,
            25,
        )
        vec_fut = pool.submit(
            mem.search_messages_vec,
            ctx.tenant_id,
            ctx.user_id,
            q_emb,
            workspace_id,
            dt_from,
            dt_to,
            25,
        )
        fts_hits = fts_fut.result()
        vec_hits = vec_fut.result()

    k = 60
    rrf_scores: Dict[str, float] = {}
    msg_map: Dict[str, Any] = {}

    for rank, (msg, _) in enumerate(fts_hits, start=1):
        rrf_scores[msg.message_id] = rrf_scores.get(msg.message_id, 0.0) + 1.0 / (k + rank)
        msg_map[msg.message_id] = msg

    for rank, (msg, _) in enumerate(vec_hits, start=1):
        rrf_scores[msg.message_id] = rrf_scores.get(msg.message_id, 0.0) + 1.0 / (k + rank)
        msg_map[msg.message_id] = msg

    ranked_ids = sorted(rrf_scores.keys(), key=lambda mid: rrf_scores[mid], reverse=True)[: max(limit, 1)]

    # Hydrate ±2 neighbor turns and coalesce overlapping windows within the same conversation
    conv_windows: Dict[str, Dict[str, Any]] = {}
    for mid in ranked_ids:
        m = msg_map[mid]
        neighbors = mem.hydrate_neighbor_window(
            ctx.tenant_id, ctx.user_id, m.conversation_id, m.message_id, window=2
        )
        entry = conv_windows.setdefault(
            m.conversation_id,
            {"score": 0.0, "matched_ids": [], "turns": {}},
        )
        entry["score"] = max(entry["score"], rrf_scores[mid])
        entry["matched_ids"].append(mid)
        for nb in neighbors:
            entry["turns"][nb.message_id] = nb

    hits: List[ConversationSearchHit] = []
    used_tokens = 0
    for cid, data in sorted(conv_windows.items(), key=lambda kv: kv[1]["score"], reverse=True):
        conv = mem.get_conversation(ctx.tenant_id, ctx.user_id, cid)
        ordered_turns = sorted(data["turns"].values(), key=lambda t: t.created_at)
        snippet_turns: List[Dict[str, Any]] = []
        for t in ordered_turns:
            turn_toks = count_tokens(t.plain_text) + 12
            if used_tokens + turn_toks > max_tokens and snippet_turns:
                break
            used_tokens += turn_toks
            snippet_turns.append(
                {
                    "message_id": t.message_id,
                    "role": t.role.value,
                    "text": t.plain_text,
                    "created_at": t.created_at.isoformat(),
                }
            )
        hits.append(
            ConversationSearchHit(
                conversation_id=cid,
                title=conv.title if conv else "Chat",
                rrf_score=round(data["score"], 5),
                matched_message_ids=data["matched_ids"],
                snippet_turns=snippet_turns,
            )
        )

    return [h.model_dump() for h in hits]


def recent_chats(
    ctx: MemoryToolContext,
    days_back: int = 7,
    limit: int = 10,
    workspace_id: Optional[str] = None,
    store: Optional[MemoryStoreProtocol] = None,
) -> List[Dict[str, Any]]:
    if ctx.is_incognito:
        return []
    mem = store or get_memory_store()
    convs = mem.list_recent_conversations(
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        days_back=days_back,
        limit=limit,
        workspace_id=workspace_id,
    )
    return [
        {
            "conversation_id": c.conversation_id,
            "title": c.title,
            "updated_at": c.updated_at.isoformat(),
            "summary_excerpt": (c.summary_text or "")[:400],
        }
        for c in convs
    ]


def _recency_decay(valid_from: datetime, reference_now: datetime) -> float:
    age_days = max((reference_now - valid_from).total_seconds() / 86400.0, 0.0)
    return math.exp(-0.02 * age_days)


def memory_search(
    ctx: MemoryToolContext,
    query: str,
    as_of: Optional[Any] = None,
    entities: Optional[List[str]] = None,
    limit: int = 8,
    store: Optional[MemoryStoreProtocol] = None,
    neo4j_driver: Any = None,
) -> List[Dict[str, Any]]:
    """
    Parallel 3-path bi-temporal memory lookup:
      1. Supabase pgvector (`user_memory_facts`)
      2. Neo4j Bi-Temporal 1-2 hop graph (`:MemoryEntity` / `:FACT`)
      3. Supabase Exact KV (`user_memory_facts`)
    Ranked by: 0.55*Relevance + 0.25*Importance + 0.20*RecencyDecay.
    """
    if ctx.is_incognito:
        return []

    mem = store or get_memory_store()
    as_of_dt = _parse_dt(as_of)
    ref_now = as_of_dt or datetime.now(timezone.utc)
    q_emb = embed_memory_text(query)

    # Path 1: pgvector semantic search first so anchor entities can feed Neo4j if entities arg empty
    vec_hits = mem.search_facts_vec(ctx.tenant_id, ctx.user_id, q_emb, as_of=as_of_dt, limit=20)

    anchor_entities = list(entities or [])
    for f, _ in vec_hits[:5]:
        if f.entity_key not in anchor_entities:
            anchor_entities.append(f.entity_key)
    # Also add salient lowercase words from query as candidate anchors
    for word in (query or "").replace("?", " ").replace(",", " ").split():
        low = word.strip().lower()
        if len(low) >= 3 and low not in anchor_entities:
            anchor_entities.append(low)

    with ThreadPoolExecutor(max_workers=2) as pool:
        neo_fut = pool.submit(
            query_bitemporal_graph,
            ctx.tenant_id,
            ctx.user_id,
            anchor_entities,
            as_of_dt,
            12,
            neo4j_driver,
        )
        kv_fut = pool.submit(
            mem.search_facts_kv,
            ctx.tenant_id,
            ctx.user_id,
            anchor_entities,
            as_of_dt,
            20,
        )
        neo_hits = neo_fut.result()
        kv_hits = kv_fut.result()

    # Deduplicate by fact_id (or source_message_id + entity + predicate)
    merged: Dict[str, Dict[str, Any]] = {}

    def _upsert_candidate(
        fact_id: str,
        entity_key: str,
        predicate: str,
        fact_value: str,
        fact_text: str,
        importance: float,
        valid_from: datetime,
        valid_to: Optional[datetime],
        source_message_id: str,
        source_conversation_id: Optional[str],
        relevance: float,
        source_tag: str,
    ) -> None:
        entry = merged.get(fact_id)
        if entry is None:
            merged[fact_id] = {
                "fact_id": fact_id,
                "entity_key": entity_key,
                "predicate": predicate,
                "fact_value": fact_value,
                "fact_text": fact_text,
                "importance": float(importance),
                "valid_from": valid_from,
                "valid_to": valid_to,
                "source_message_id": source_message_id,
                "source_conversation_id": source_conversation_id,
                "relevance": float(relevance),
                "sources": [source_tag],
            }
        else:
            entry["relevance"] = max(entry["relevance"], float(relevance))
            if source_tag not in entry["sources"]:
                entry["sources"].append(source_tag)

    for f, sim in vec_hits:
        _upsert_candidate(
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
            max(0.0, min(1.0, sim)),
            "pgvector",
        )

    for f in kv_hits:
        _upsert_candidate(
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
            0.85,
            "exact_kv",
        )

    for row in neo_hits:
        vf = _parse_dt(row.get("valid_from")) or ref_now
        vt = _parse_dt(row.get("valid_to"))
        hop = int(row.get("hop", 1))
        rel_score = 0.88 if hop == 1 else 0.72
        ent = str(row.get("entity_key", ""))
        pred = str(row.get("predicate", ""))
        val = str(row.get("fact_value", ""))
        _upsert_candidate(
            str(row.get("fact_id")),
            ent,
            pred,
            val,
            f"{ent} {pred.lower().replace('_', ' ')} {val}",
            float(row.get("importance", 0.5)),
            vf,
            vt,
            str(row.get("source_message_id", "")),
            None,
            rel_score,
            "neo4j",
        )

    ranked_hits: List[MemorySearchHit] = []
    # Also deduplicate by (source_message_id, entity_key, predicate, fact_value)
    seen_semantic_keys = set()
    for item in merged.values():
        sem_key = (
            item["source_message_id"],
            item["entity_key"],
            item["predicate"],
            item["fact_value"],
        )
        if sem_key in seen_semantic_keys:
            continue
        seen_semantic_keys.add(sem_key)
        decay = _recency_decay(item["valid_from"], ref_now)
        score = 0.55 * item["relevance"] + 0.25 * item["importance"] + 0.20 * decay
        ranked_hits.append(
            MemorySearchHit(
                fact_id=item["fact_id"],
                entity_key=item["entity_key"],
                predicate=item["predicate"],
                fact_value=item["fact_value"],
                fact_text=item["fact_text"],
                score=round(score, 4),
                importance=item["importance"],
                valid_from=item["valid_from"],
                valid_to=item["valid_to"],
                source_message_id=item["source_message_id"],
                source_conversation_id=item["source_conversation_id"],
                sources=item["sources"],
            )
        )

    ranked_hits.sort(key=lambda h: h.score, reverse=True)
    return [h.model_dump(mode="json") for h in ranked_hits[: min(max(limit, 1), 8)]]


def memory_diary_update(
    ctx: MemoryToolContext,
    block_label: str,
    action: str,
    content: str,
    store: Optional[MemoryStoreProtocol] = None,
) -> Dict[str, Any]:
    if ctx.is_incognito:
        raise PermissionError("Memory Diary updates are disabled in incognito mode.")
    mem = store or get_memory_store()
    lbl = DiaryBlockLabel(block_label)
    scope_type = DiaryScopeType.WORKSPACE if ctx.workspace_id else DiaryScopeType.USER
    scope_id = ctx.workspace_id or ctx.user_id

    updated = mem.upsert_diary_block(
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        scope_type=scope_type,
        scope_id=scope_id,
        block_label=lbl,
        action=action,
        content=content,
        source_origin="agent_confirmed",
    )
    return {
        "status": "updated",
        "block_label": updated.block_label.value,
        "version": updated.version,
        "note": "Saved to Memory Diary; active in future sessions or after next compaction checkpoint.",
    }


def execute_memory_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    ctx: MemoryToolContext,
    store: Optional[MemoryStoreProtocol] = None,
    neo4j_driver: Any = None,
) -> str:
    """Server-side dispatcher injecting authenticated (tenant_id, user_id) and enforcing incognito."""
    if ctx.is_incognito:
        raise PermissionError("All memory tools are disabled when is_incognito=true.")

    args = dict(arguments or {})
    # Defensive strip: never honor tenant_id or user_id if hallucinated by model
    args.pop("tenant_id", None)
    args.pop("user_id", None)

    if tool_name == "conversation_search":
        res = conversation_search(
            ctx,
            query=str(args.get("query", "")),
            workspace_id=args.get("workspace_id"),
            date_from=args.get("date_from"),
            date_to=args.get("date_to"),
            limit=int(args.get("limit", 5)),
            store=store,
        )
        return json.dumps(res, default=str)

    if tool_name == "recent_chats":
        res = recent_chats(
            ctx,
            days_back=int(args.get("days_back", 7)),
            limit=int(args.get("limit", 10)),
            workspace_id=args.get("workspace_id"),
            store=store,
        )
        return json.dumps(res, default=str)

    if tool_name == "memory_search":
        res = memory_search(
            ctx,
            query=str(args.get("query", "")),
            as_of=args.get("as_of"),
            entities=args.get("entities"),
            limit=int(args.get("limit", 8)),
            store=store,
            neo4j_driver=neo4j_driver,
        )
        return json.dumps(res, default=str)

    if tool_name == "memory_diary_update":
        res = memory_diary_update(
            ctx,
            block_label=str(args["block_label"]),
            action=str(args.get("action", "replace")),
            content=str(args.get("content", "")),
            store=store,
        )
        return json.dumps(res, default=str)

    raise ValueError(f"Unknown memory tool: {tool_name}")
