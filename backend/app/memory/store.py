"""
Multi-Tenant Memory & Context Store.

Supports:
  1. Direct PostgreSQL / Supavisor Transaction Pool (`SUPABASE_DB_URL`) using
     `psycopg` with transaction-local `set_config('app.current_tenant_id', ..., true)`,
     `set_config('app.current_user_id', ..., true)`, and `SET LOCAL hnsw.iterative_scan = relaxed_order`.
  2. In-memory RLS-enforcing store (`InMemoryMemoryStore`) for zero-dependency
     unit/integration testing and local fallback when `SUPABASE_DB_URL` is unset.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple
from uuid import uuid4

from ..config import Config
from .embeddings import cosine_similarity, count_tokens
from .schemas import (
    ContentBlock,
    ConversationRecord,
    DiaryBlock,
    DiaryBlockLabel,
    DiaryScopeType,
    MemoryFact,
    MemoryMessage,
    MessageRole,
    MessageStatus,
)

logger = logging.getLogger(__name__)


def _temporal_matches(
    valid_from: datetime,
    valid_to: Optional[datetime],
    as_of: Optional[datetime],
) -> bool:
    if as_of is None:
        return valid_to is None
    return valid_from <= as_of and (valid_to is None or valid_to > as_of)


class MemoryStoreProtocol(Protocol):
    def create_or_get_conversation(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: Optional[str] = None,
        title: str = "New Chat",
        workspace_id: Optional[str] = None,
        is_incognito: bool = False,
    ) -> ConversationRecord: ...

    def get_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> Optional[ConversationRecord]: ...

    def update_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str, **fields: Any
    ) -> Optional[ConversationRecord]: ...

    def list_recent_conversations(
        self,
        tenant_id: str,
        user_id: str,
        days_back: int = 7,
        limit: int = 10,
        workspace_id: Optional[str] = None,
    ) -> List[ConversationRecord]: ...

    def append_message(self, msg: MemoryMessage) -> MemoryMessage: ...

    def update_message_embedding(
        self, tenant_id: str, user_id: str, message_id: str, embedding: List[float]
    ) -> None: ...

    def load_active_branch(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        leaf_id: Optional[str] = None,
        stop_before_id: Optional[str] = None,
    ) -> List[MemoryMessage]: ...

    def hydrate_neighbor_window(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        target_message_id: str,
        window: int = 2,
    ) -> List[MemoryMessage]: ...

    def search_messages_fts(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]: ...

    def search_messages_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]: ...

    def get_diary_blocks(
        self, tenant_id: str, user_id: str, scope_id: Optional[str] = None
    ) -> List[DiaryBlock]: ...

    def upsert_diary_block(
        self,
        tenant_id: str,
        user_id: str,
        scope_type: DiaryScopeType,
        scope_id: str,
        block_label: DiaryBlockLabel,
        action: str,
        content: str,
        source_origin: str = "user_explicit",
    ) -> DiaryBlock: ...

    def upsert_bitemporal_fact(self, fact: MemoryFact) -> Tuple[MemoryFact, int]: ...

    def search_facts_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[Tuple[MemoryFact, float]]: ...

    def search_facts_kv(
        self,
        tenant_id: str,
        user_id: str,
        entities: List[str],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[MemoryFact]: ...

    def erase_all_user_memory(self, tenant_id: str, user_id: str) -> Dict[str, int]: ...


class InMemoryMemoryStore:
    """
    Thread-safe in-memory implementation mirroring PostgreSQL RLS, branching trees,
    BM25/FTS + cosine vector search, diary caps, and bi-temporal fact soft-invalidation.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conversations: Dict[Tuple[str, str], ConversationRecord] = {}
        self._messages: Dict[Tuple[str, str], MemoryMessage] = {}
        self._diary: Dict[Tuple[str, str, str, str, str], DiaryBlock] = {}
        self._facts: Dict[Tuple[str, str], MemoryFact] = {}
        self._fact_idempotency: set[Tuple[str, str, str, str, str]] = set()

    def create_or_get_conversation(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: Optional[str] = None,
        title: str = "New Chat",
        workspace_id: Optional[str] = None,
        is_incognito: bool = False,
    ) -> ConversationRecord:
        cid = conversation_id or str(uuid4())
        key = (tenant_id, cid)
        with self._lock:
            existing = self._conversations.get(key)
            if existing is not None:
                if existing.user_id != user_id:
                    raise PermissionError("Cross-user conversation access denied by RLS.")
                return existing.model_copy(deep=True)
            rec = ConversationRecord(
                tenant_id=tenant_id,
                conversation_id=cid,
                user_id=user_id,
                workspace_id=workspace_id,
                is_incognito=is_incognito,
                title=title or "New Chat",
            )
            self._conversations[key] = rec
            return rec.model_copy(deep=True)

    def get_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> Optional[ConversationRecord]:
        with self._lock:
            rec = self._conversations.get((tenant_id, conversation_id))
            if rec is None or rec.user_id != user_id:
                return None
            return rec.model_copy(deep=True)

    def update_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str, **fields: Any
    ) -> Optional[ConversationRecord]:
        with self._lock:
            key = (tenant_id, conversation_id)
            rec = self._conversations.get(key)
            if rec is None or rec.user_id != user_id:
                return None
            data = rec.model_dump()
            for k, v in fields.items():
                if k in data:
                    data[k] = v
            data["updated_at"] = datetime.now(timezone.utc)
            updated = ConversationRecord.model_validate(data)
            self._conversations[key] = updated
            return updated.model_copy(deep=True)

    def list_recent_conversations(
        self,
        tenant_id: str,
        user_id: str,
        days_back: int = 7,
        limit: int = 10,
        workspace_id: Optional[str] = None,
    ) -> List[ConversationRecord]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(days_back, 1))
        with self._lock:
            hits = [
                c.model_copy(deep=True)
                for c in self._conversations.values()
                if c.tenant_id == tenant_id
                and c.user_id == user_id
                and not c.is_incognito
                and c.updated_at >= cutoff
                and (workspace_id is None or c.workspace_id == workspace_id)
            ]
        hits.sort(key=lambda c: c.updated_at, reverse=True)
        return hits[:limit]

    def append_message(self, msg: MemoryMessage) -> MemoryMessage:
        with self._lock:
            conv_key = (msg.tenant_id, msg.conversation_id)
            conv = self._conversations.get(conv_key)
            if conv is None or conv.user_id != msg.user_id:
                raise PermissionError("Cannot insert message into foreign tenant/user conversation.")

            if msg.token_count == 0 and msg.plain_text:
                msg = msg.model_copy(update={"token_count": count_tokens(msg.plain_text)})

            # Compute sibling_index among siblings sharing parent_message_id
            siblings = [
                m
                for m in self._messages.values()
                if m.tenant_id == msg.tenant_id
                and m.conversation_id == msg.conversation_id
                and m.parent_message_id == msg.parent_message_id
            ]
            if msg.sibling_index == 0 and siblings:
                msg = msg.model_copy(update={"sibling_index": len(siblings)})

            stored = msg.model_copy(deep=True)
            self._messages[(stored.tenant_id, stored.message_id)] = stored

            conv.active_leaf_id = stored.message_id
            conv.active_leaf_ts = stored.created_at
            conv.updated_at = datetime.now(timezone.utc)
            return stored.model_copy(deep=True)

    def update_message_embedding(
        self, tenant_id: str, user_id: str, message_id: str, embedding: List[float]
    ) -> None:
        with self._lock:
            msg = self._messages.get((tenant_id, message_id))
            if msg is not None and msg.user_id == user_id:
                msg.embedding = list(embedding)

    def load_active_branch(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        leaf_id: Optional[str] = None,
        stop_before_id: Optional[str] = None,
    ) -> List[MemoryMessage]:
        with self._lock:
            conv = self._conversations.get((tenant_id, conversation_id))
            if conv is None or conv.user_id != user_id:
                return []
            cur_id = leaf_id or conv.active_leaf_id
            if not cur_id:
                return []

            chain: List[MemoryMessage] = []
            visited = set()
            while cur_id and cur_id != stop_before_id and cur_id not in visited and len(chain) < 500:
                visited.add(cur_id)
                msg = self._messages.get((tenant_id, cur_id))
                if msg is None or msg.user_id != user_id or msg.conversation_id != conversation_id:
                    break
                chain.append(msg.model_copy(deep=True))
                cur_id = msg.parent_message_id

            chain.reverse()
            return chain

    def hydrate_neighbor_window(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        target_message_id: str,
        window: int = 2,
    ) -> List[MemoryMessage]:
        branch = self.load_active_branch(tenant_id, user_id, conversation_id)
        for idx, m in enumerate(branch):
            if m.message_id == target_message_id:
                start = max(0, idx - window)
                end = min(len(branch), idx + window + 1)
                return branch[start:end]
        # If matched message is on an alternate branch, walk from target_message_id back `window` steps
        alt = self.load_active_branch(tenant_id, user_id, conversation_id, leaf_id=target_message_id)
        return alt[-(window + 1) :] if alt else []

    def search_messages_fts(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]:
        terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]+", query or "") if len(t) >= 2]
        if not terms:
            return []
        scored: List[Tuple[MemoryMessage, float]] = []
        with self._lock:
            for m in self._messages.values():
                if m.tenant_id != tenant_id or m.user_id != user_id:
                    continue
                conv = self._conversations.get((tenant_id, m.conversation_id))
                if conv is None or conv.is_incognito:
                    continue
                if workspace_id is not None and conv.workspace_id != workspace_id:
                    continue
                if date_from is not None and m.created_at < date_from:
                    continue
                if date_to is not None and m.created_at > date_to:
                    continue
                txt = (m.plain_text or "").lower()
                if not txt:
                    continue
                hits = sum(txt.count(t) for t in terms)
                if hits > 0:
                    rank = hits / (1.0 + math.log1p(len(txt.split())))
                    scored.append((m.model_copy(deep=True), float(rank)))
        scored.sort(key=lambda kv: (kv[1], kv[0].created_at), reverse=True)
        return scored[:limit]

    def search_messages_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]:
        scored: List[Tuple[MemoryMessage, float]] = []
        with self._lock:
            for m in self._messages.values():
                if m.tenant_id != tenant_id or m.user_id != user_id or not m.embedding:
                    continue
                conv = self._conversations.get((tenant_id, m.conversation_id))
                if conv is None or conv.is_incognito:
                    continue
                if workspace_id is not None and conv.workspace_id != workspace_id:
                    continue
                if date_from is not None and m.created_at < date_from:
                    continue
                if date_to is not None and m.created_at > date_to:
                    continue
                sim = cosine_similarity(query_embedding, m.embedding)
                scored.append((m.model_copy(deep=True), sim))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:limit]

    def get_diary_blocks(
        self, tenant_id: str, user_id: str, scope_id: Optional[str] = None
    ) -> List[DiaryBlock]:
        with self._lock:
            blocks = [
                b.model_copy(deep=True)
                for b in self._diary.values()
                if b.tenant_id == tenant_id
                and b.user_id == user_id
                and (scope_id is None or b.scope_id in (user_id, scope_id))
            ]
        blocks.sort(key=lambda b: (b.scope_type.value, b.block_label.value))
        return blocks

    def upsert_diary_block(
        self,
        tenant_id: str,
        user_id: str,
        scope_type: DiaryScopeType,
        scope_id: str,
        block_label: DiaryBlockLabel,
        action: str,
        content: str,
        source_origin: str = "user_explicit",
    ) -> DiaryBlock:
        with self._lock:
            key = (tenant_id, user_id, scope_type.value, scope_id, block_label.value)
            existing = self._diary.get(key)
            if action == "append" and existing and existing.block_value:
                new_val = (existing.block_value.rstrip() + "\n" + (content or "").strip()).strip()
            else:
                new_val = (content or "").strip()

            if len(new_val) > Config.MEMORY_DIARY_MAX_BLOCK_CHARS:
                raise ValueError(
                    f"Diary block exceeds {Config.MEMORY_DIARY_MAX_BLOCK_CHARS} characters."
                )

            # Enforce total 1,500-token combined cap across user/workspace diary blocks
            other_tokens = sum(
                count_tokens(b.block_value)
                for k, b in self._diary.items()
                if b.tenant_id == tenant_id
                and b.user_id == user_id
                and b.scope_id in (user_id, scope_id)
                and k != key
            )
            if other_tokens + count_tokens(new_val) > Config.MEMORY_DIARY_MAX_TOKENS:
                raise ValueError(
                    f"Combined Memory Diary exceeds {Config.MEMORY_DIARY_MAX_TOKENS} tokens."
                )

            version = (existing.version + 1) if existing else 1
            block = DiaryBlock(
                tenant_id=tenant_id,
                user_id=user_id,
                scope_type=scope_type,
                scope_id=scope_id,
                block_label=block_label,
                block_value=new_val,
                source_origin=source_origin,
                version=version,
            )
            self._diary[key] = block
            return block.model_copy(deep=True)

    def upsert_bitemporal_fact(self, fact: MemoryFact) -> Tuple[MemoryFact, int]:
        ent = fact.entity_key.strip().lower()
        pred = fact.predicate.strip().upper()
        val = fact.fact_value.strip()
        idem_key = (fact.tenant_id, fact.source_message_id, ent, pred, val)

        with self._lock:
            if idem_key in self._fact_idempotency:
                for existing in self._facts.values():
                    if (
                        existing.tenant_id == fact.tenant_id
                        and existing.source_message_id == fact.source_message_id
                        and existing.entity_key == ent
                        and existing.predicate == pred
                        and existing.fact_value == val
                    ):
                        return existing.model_copy(deep=True), 0

            # Soft-invalidate contradicting active facts for (tenant_id, user_id, entity_key, predicate)
            invalidated = 0
            for existing in self._facts.values():
                if (
                    existing.tenant_id == fact.tenant_id
                    and existing.user_id == fact.user_id
                    and existing.entity_key == ent
                    and existing.predicate == pred
                    and existing.valid_to is None
                ):
                    existing.valid_to = fact.valid_from
                    invalidated += 1

            stored = fact.model_copy(
                update={"entity_key": ent, "predicate": pred, "fact_value": val}
            )
            self._facts[(stored.tenant_id, stored.fact_id)] = stored
            self._fact_idempotency.add(idem_key)
            return stored.model_copy(deep=True), invalidated

    def search_facts_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[Tuple[MemoryFact, float]]:
        scored: List[Tuple[MemoryFact, float]] = []
        with self._lock:
            for f in self._facts.values():
                if f.tenant_id != tenant_id or f.user_id != user_id:
                    continue
                if not _temporal_matches(f.valid_from, f.valid_to, as_of):
                    continue
                sim = cosine_similarity(query_embedding, f.embedding)
                scored.append((f.model_copy(deep=True), sim))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:limit]

    def search_facts_kv(
        self,
        tenant_id: str,
        user_id: str,
        entities: List[str],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[MemoryFact]:
        targets = {e.strip().lower() for e in entities if e and e.strip()}
        if not targets:
            return []
        hits: List[MemoryFact] = []
        with self._lock:
            for f in self._facts.values():
                if f.tenant_id != tenant_id or f.user_id != user_id:
                    continue
                if not _temporal_matches(f.valid_from, f.valid_to, as_of):
                    continue
                if f.entity_key in targets or f.fact_value.lower() in targets:
                    hits.append(f.model_copy(deep=True))
        hits.sort(key=lambda f: f.valid_from, reverse=True)
        return hits[:limit]

    def erase_all_user_memory(self, tenant_id: str, user_id: str) -> Dict[str, int]:
        with self._lock:
            conv_del = [
                k for k, c in self._conversations.items() if c.tenant_id == tenant_id and c.user_id == user_id
            ]
            for k in conv_del:
                del self._conversations[k]

            msg_del = [
                k for k, m in self._messages.items() if m.tenant_id == tenant_id and m.user_id == user_id
            ]
            for k in msg_del:
                del self._messages[k]

            diary_del = [
                k for k, d in self._diary.items() if d.tenant_id == tenant_id and d.user_id == user_id
            ]
            for k in diary_del:
                del self._diary[k]

            fact_del = [
                k for k, f in self._facts.items() if f.tenant_id == tenant_id and f.user_id == user_id
            ]
            for k in fact_del:
                del self._facts[k]

            self._fact_idempotency = {
                ik for ik in self._fact_idempotency if ik[0] != tenant_id
            }

        return {
            "conversations_deleted": len(conv_del),
            "messages_deleted": len(msg_del),
            "diary_blocks_deleted": len(diary_del),
            "facts_deleted": len(fact_del),
        }


class PostgresMemoryStore:
    """
    Production Supavisor-safe PostgreSQL + pgvector store backed by SQLAlchemy 2.0 ORM.
    Every transaction executes transaction-local `set_config` for RLS and
    `SET LOCAL hnsw.iterative_scan = relaxed_order` for filtered HNSW vector queries.
    """

    def __init__(self, db_url: str) -> None:
        from .db import build_session_factory, build_supabase_engine

        self.engine = build_supabase_engine(db_url)
        self.session_factory = build_session_factory(self.engine)

    @staticmethod
    def _orm_to_conv(row: Any) -> ConversationRecord:
        return ConversationRecord(
            tenant_id=str(row.tenant_id),
            conversation_id=str(row.conversation_id),
            user_id=str(row.user_id),
            workspace_id=str(row.workspace_id) if row.workspace_id else None,
            is_incognito=bool(row.is_incognito),
            title=row.title or "New Chat",
            active_leaf_id=str(row.active_leaf_id) if row.active_leaf_id else None,
            active_leaf_ts=row.active_leaf_ts,
            summary_text=row.summary_text,
            summary_up_to_id=str(row.summary_up_to_id) if row.summary_up_to_id else None,
            summary_token_count=int(row.summary_token_count or 0),
            session_metadata=row.session_metadata or {},
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _orm_to_msg(row: Any) -> MemoryMessage:
        blocks = [ContentBlock.model_validate(b) for b in (row.content_blocks or [])]
        return MemoryMessage(
            tenant_id=str(row.tenant_id),
            message_id=str(row.message_id),
            conversation_id=str(row.conversation_id),
            user_id=str(row.user_id),
            parent_message_id=str(row.parent_message_id) if row.parent_message_id else None,
            parent_created_at=row.parent_created_at,
            sibling_index=int(row.sibling_index or 0),
            role=MessageRole(row.role),
            content_blocks=blocks,
            plain_text=row.plain_text or "",
            token_count=int(row.token_count or 0),
            routing_meta=row.routing_meta,
            token_usage=row.token_usage,
            status=MessageStatus(row.status),
            created_at=row.created_at,
        )

    @staticmethod
    def _orm_to_fact(row: Any) -> MemoryFact:
        return MemoryFact(
            tenant_id=str(row.tenant_id),
            fact_id=str(row.fact_id),
            user_id=str(row.user_id),
            entity_key=row.entity_key,
            predicate=row.predicate,
            fact_value=row.fact_value,
            fact_text=row.fact_text,
            importance=float(row.importance),
            valid_from=row.valid_from,
            valid_to=row.valid_to,
            ingested_at=row.ingested_at,
            source_message_id=str(row.source_message_id),
            source_conversation_id=str(row.source_conversation_id),
            provenance=row.provenance,
        )

    def create_or_get_conversation(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: Optional[str] = None,
        title: str = "New Chat",
        workspace_id: Optional[str] = None,
        is_incognito: bool = False,
    ) -> ConversationRecord:
        from uuid import UUID
        from sqlalchemy import select
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from .db import tx_context_session
        from .models import ConversationORM

        cid = conversation_id or str(uuid4())
        t_uuid, c_uuid, u_uuid = UUID(tenant_id), UUID(cid), UUID(user_id)
        w_uuid = UUID(workspace_id) if workspace_id else None

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            stmt = (
                pg_insert(ConversationORM)
                .values(
                    tenant_id=t_uuid,
                    conversation_id=c_uuid,
                    user_id=u_uuid,
                    workspace_id=w_uuid,
                    is_incognito=is_incognito,
                    title=title or "New Chat",
                )
                .on_conflict_do_nothing(index_elements=["tenant_id", "conversation_id"])
            )
            session.execute(stmt)
            row = session.scalar(
                select(ConversationORM).where(
                    ConversationORM.tenant_id == t_uuid,
                    ConversationORM.conversation_id == c_uuid,
                )
            )
            if row is None:
                raise PermissionError("Conversation not accessible under tenant/user RLS.")
            return self._orm_to_conv(row)

    def get_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> Optional[ConversationRecord]:
        from uuid import UUID
        from sqlalchemy import select
        from .db import tx_context_session
        from .models import ConversationORM

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            row = session.scalar(
                select(ConversationORM).where(
                    ConversationORM.tenant_id == UUID(tenant_id),
                    ConversationORM.conversation_id == UUID(conversation_id),
                )
            )
            return self._orm_to_conv(row) if row else None

    def update_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str, **fields: Any
    ) -> Optional[ConversationRecord]:
        from uuid import UUID
        from sqlalchemy import func, update
        from .db import tx_context_session
        from .models import ConversationORM

        allowed = {
            "title",
            "active_leaf_id",
            "active_leaf_ts",
            "summary_text",
            "summary_up_to_id",
            "summary_token_count",
            "session_metadata",
        }
        updates: Dict[str, Any] = {}
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("active_leaf_id", "summary_up_to_id") and isinstance(v, str):
                updates[k] = UUID(v)
            else:
                updates[k] = v

        if not updates:
            return self.get_conversation(tenant_id, user_id, conversation_id)
        updates["updated_at"] = func.now()

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            session.execute(
                update(ConversationORM)
                .where(
                    ConversationORM.tenant_id == UUID(tenant_id),
                    ConversationORM.conversation_id == UUID(conversation_id),
                )
                .values(**updates)
            )
        return self.get_conversation(tenant_id, user_id, conversation_id)

    def list_recent_conversations(
        self,
        tenant_id: str,
        user_id: str,
        days_back: int = 7,
        limit: int = 10,
        workspace_id: Optional[str] = None,
    ) -> List[ConversationRecord]:
        from uuid import UUID
        from sqlalchemy import select
        from .db import tx_context_session
        from .models import ConversationORM

        cutoff = datetime.now(timezone.utc) - timedelta(days=max(days_back, 1))
        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            q = select(ConversationORM).where(
                ConversationORM.tenant_id == UUID(tenant_id),
                ConversationORM.user_id == UUID(user_id),
                ConversationORM.is_incognito.is_(False),
                ConversationORM.updated_at >= cutoff,
            )
            if workspace_id:
                q = q.where(ConversationORM.workspace_id == UUID(workspace_id))
            q = q.order_by(ConversationORM.updated_at.desc()).limit(limit)
            return [self._orm_to_conv(r) for r in session.scalars(q).all()]

    def append_message(self, msg: MemoryMessage) -> MemoryMessage:
        from uuid import UUID
        from sqlalchemy import func, select, update
        from .db import tx_context_session
        from .models import ConversationORM, MessageORM

        toks = msg.token_count or count_tokens(msg.plain_text)
        t_uuid = UUID(msg.tenant_id)
        c_uuid = UUID(msg.conversation_id)
        u_uuid = UUID(msg.user_id)
        m_uuid = UUID(msg.message_id)
        p_uuid = UUID(msg.parent_message_id) if msg.parent_message_id else None

        with tx_context_session(self.session_factory, msg.tenant_id, msg.user_id) as session:
            sib_idx = msg.sibling_index
            if sib_idx == 0:
                existing_sibs = session.scalar(
                    select(func.count(MessageORM.message_id)).where(
                        MessageORM.tenant_id == t_uuid,
                        MessageORM.conversation_id == c_uuid,
                        MessageORM.parent_message_id == p_uuid,
                    )
                )
                sib_idx = int(existing_sibs or 0)

            orm_msg = MessageORM(
                tenant_id=t_uuid,
                message_id=m_uuid,
                conversation_id=c_uuid,
                user_id=u_uuid,
                parent_message_id=p_uuid,
                parent_created_at=msg.parent_created_at,
                sibling_index=sib_idx,
                role=msg.role.value,
                content_blocks=[b.model_dump(exclude_none=True) for b in msg.content_blocks],
                plain_text=msg.plain_text,
                embedding=msg.embedding,
                token_count=toks,
                routing_meta=msg.routing_meta,
                token_usage=msg.token_usage,
                status=msg.status.value,
                created_at=msg.created_at,
            )
            session.add(orm_msg)
            session.execute(
                update(ConversationORM)
                .where(
                    ConversationORM.tenant_id == t_uuid,
                    ConversationORM.conversation_id == c_uuid,
                )
                .values(active_leaf_id=m_uuid, active_leaf_ts=msg.created_at, updated_at=func.now())
            )
        return msg.model_copy(update={"token_count": toks, "sibling_index": sib_idx})

    def update_message_embedding(
        self, tenant_id: str, user_id: str, message_id: str, embedding: List[float]
    ) -> None:
        from uuid import UUID
        from sqlalchemy import update
        from .db import tx_context_session
        from .models import MessageORM

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            session.execute(
                update(MessageORM)
                .where(
                    MessageORM.tenant_id == UUID(tenant_id),
                    MessageORM.message_id == UUID(message_id),
                )
                .values(embedding=embedding)
            )

    def load_active_branch(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        leaf_id: Optional[str] = None,
        stop_before_id: Optional[str] = None,
    ) -> List[MemoryMessage]:
        from uuid import UUID
        from sqlalchemy import literal, select
        from sqlalchemy.orm import aliased
        from .db import tx_context_session
        from .models import MessageORM

        conv = self.get_conversation(tenant_id, user_id, conversation_id)
        target_leaf = leaf_id or (conv.active_leaf_id if conv else None)
        if not target_leaf:
            return []

        t_uuid, u_uuid, c_uuid = UUID(tenant_id), UUID(user_id), UUID(conversation_id)
        l_uuid = UUID(target_leaf)
        stop_uuid = UUID(stop_before_id) if stop_before_id else None

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            base_filters = [
                MessageORM.tenant_id == t_uuid,
                MessageORM.user_id == u_uuid,
                MessageORM.conversation_id == c_uuid,
                MessageORM.message_id == l_uuid,
            ]
            if stop_uuid is not None:
                base_filters.append(MessageORM.message_id != stop_uuid)

            branch_cte = (
                select(MessageORM, literal(0).label("depth"))
                .where(*base_filters)
                .cte(name="branch", recursive=True)
            )

            parent = aliased(MessageORM)
            rec_filters = [
                parent.tenant_id == t_uuid,
                parent.user_id == u_uuid,
                parent.conversation_id == c_uuid,
                parent.message_id == branch_cte.c.parent_message_id,
                branch_cte.c.depth < 500,
            ]
            if stop_uuid is not None:
                rec_filters.append(parent.message_id != stop_uuid)

            branch_cte = branch_cte.union_all(
                select(parent, (branch_cte.c.depth + 1).label("depth")).where(*rec_filters)
            )

            msg_alias = aliased(MessageORM, branch_cte)
            rows = session.scalars(
                select(msg_alias).order_by(branch_cte.c.depth.desc())
            ).all()
            return [self._orm_to_msg(r) for r in rows]

    def hydrate_neighbor_window(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        target_message_id: str,
        window: int = 2,
    ) -> List[MemoryMessage]:
        branch = self.load_active_branch(tenant_id, user_id, conversation_id)
        for idx, m in enumerate(branch):
            if m.message_id == target_message_id:
                return branch[max(0, idx - window) : min(len(branch), idx + window + 1)]
        alt = self.load_active_branch(tenant_id, user_id, conversation_id, leaf_id=target_message_id)
        return alt[-(window + 1) :] if alt else []

    def search_messages_fts(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]:
        from uuid import UUID
        from sqlalchemy import func, select
        from .db import tx_context_session
        from .models import ConversationORM, MessageORM

        tsq = func.websearch_to_tsquery("english", query)
        rank_expr = func.ts_rank_cd(MessageORM.search_tsv, tsq).label("rank")

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            q = (
                select(MessageORM, rank_expr)
                .join(
                    ConversationORM,
                    (ConversationORM.tenant_id == MessageORM.tenant_id)
                    & (ConversationORM.conversation_id == MessageORM.conversation_id),
                )
                .where(
                    MessageORM.tenant_id == UUID(tenant_id),
                    MessageORM.user_id == UUID(user_id),
                    ConversationORM.is_incognito.is_(False),
                    MessageORM.search_tsv.op("@@")(tsq),
                )
            )
            if workspace_id:
                q = q.where(ConversationORM.workspace_id == UUID(workspace_id))
            if date_from:
                q = q.where(MessageORM.created_at >= date_from)
            if date_to:
                q = q.where(MessageORM.created_at <= date_to)
            q = q.order_by(rank_expr.desc(), MessageORM.created_at.desc()).limit(limit)
            return [(self._orm_to_msg(row[0]), float(row[1])) for row in session.execute(q).all()]

    def search_messages_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        workspace_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 25,
    ) -> List[Tuple[MemoryMessage, float]]:
        from uuid import UUID
        from sqlalchemy import select
        from .db import tx_context_session
        from .models import ConversationORM, MessageORM

        dist_expr = MessageORM.embedding.cosine_distance(query_embedding)
        sim_expr = (1.0 - dist_expr).label("similarity")

        with tx_context_session(self.session_factory, tenant_id, user_id, hnsw_iterative=True) as session:
            q = (
                select(MessageORM, sim_expr)
                .join(
                    ConversationORM,
                    (ConversationORM.tenant_id == MessageORM.tenant_id)
                    & (ConversationORM.conversation_id == MessageORM.conversation_id),
                )
                .where(
                    MessageORM.tenant_id == UUID(tenant_id),
                    MessageORM.user_id == UUID(user_id),
                    ConversationORM.is_incognito.is_(False),
                    MessageORM.embedding.is_not(None),
                )
            )
            if workspace_id:
                q = q.where(ConversationORM.workspace_id == UUID(workspace_id))
            if date_from:
                q = q.where(MessageORM.created_at >= date_from)
            if date_to:
                q = q.where(MessageORM.created_at <= date_to)
            q = q.order_by(dist_expr).limit(limit)
            return [(self._orm_to_msg(row[0]), float(row[1])) for row in session.execute(q).all()]

    def get_diary_blocks(
        self, tenant_id: str, user_id: str, scope_id: Optional[str] = None
    ) -> List[DiaryBlock]:
        from uuid import UUID
        from sqlalchemy import select
        from .db import tx_context_session
        from .models import UserMemoryDiaryORM

        t_uuid, u_uuid = UUID(tenant_id), UUID(user_id)
        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            q = select(UserMemoryDiaryORM).where(
                UserMemoryDiaryORM.tenant_id == t_uuid,
                UserMemoryDiaryORM.user_id == u_uuid,
            )
            if scope_id:
                q = q.where(UserMemoryDiaryORM.scope_id.in_([u_uuid, UUID(scope_id)]))
            q = q.order_by(UserMemoryDiaryORM.scope_type, UserMemoryDiaryORM.block_label)
            return [
                DiaryBlock(
                    tenant_id=str(r.tenant_id),
                    user_id=str(r.user_id),
                    scope_type=DiaryScopeType(r.scope_type),
                    scope_id=str(r.scope_id),
                    block_label=DiaryBlockLabel(r.block_label),
                    block_value=r.block_value,
                    source_origin=r.source_origin,
                    version=int(r.version),
                    updated_at=r.updated_at,
                )
                for r in session.scalars(q).all()
            ]

    def upsert_diary_block(
        self,
        tenant_id: str,
        user_id: str,
        scope_type: DiaryScopeType,
        scope_id: str,
        block_label: DiaryBlockLabel,
        action: str,
        content: str,
        source_origin: str = "user_explicit",
    ) -> DiaryBlock:
        from uuid import UUID
        from sqlalchemy import func
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from .db import tx_context_session
        from .models import UserMemoryDiaryORM

        blocks = self.get_diary_blocks(tenant_id, user_id, scope_id)
        existing = next(
            (b for b in blocks if b.scope_type == scope_type and b.scope_id == scope_id and b.block_label == block_label),
            None,
        )
        new_val = (
            (existing.block_value.rstrip() + "\n" + (content or "").strip()).strip()
            if (action == "append" and existing and existing.block_value)
            else (content or "").strip()
        )
        if len(new_val) > Config.MEMORY_DIARY_MAX_BLOCK_CHARS:
            raise ValueError(f"Diary block exceeds {Config.MEMORY_DIARY_MAX_BLOCK_CHARS} chars.")

        other_tokens = sum(
            count_tokens(b.block_value)
            for b in blocks
            if not (b.scope_type == scope_type and b.scope_id == scope_id and b.block_label == block_label)
        )
        if other_tokens + count_tokens(new_val) > Config.MEMORY_DIARY_MAX_TOKENS:
            raise ValueError(f"Combined Memory Diary exceeds {Config.MEMORY_DIARY_MAX_TOKENS} tokens.")

        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            stmt = pg_insert(UserMemoryDiaryORM).values(
                tenant_id=UUID(tenant_id),
                user_id=UUID(user_id),
                scope_type=scope_type.value,
                scope_id=UUID(scope_id),
                block_label=block_label.value,
                block_value=new_val,
                source_origin=source_origin,
                version=1,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["tenant_id", "user_id", "scope_type", "scope_id", "block_label"],
                set_={
                    "block_value": stmt.excluded.block_value,
                    "source_origin": stmt.excluded.source_origin,
                    "version": UserMemoryDiaryORM.version + 1,
                    "updated_at": func.now(),
                },
            ).returning(UserMemoryDiaryORM.version, UserMemoryDiaryORM.updated_at)
            ver, upd = session.execute(stmt).one()
            return DiaryBlock(
                tenant_id=tenant_id,
                user_id=user_id,
                scope_type=scope_type,
                scope_id=scope_id,
                block_label=block_label,
                block_value=new_val,
                source_origin=source_origin,
                version=int(ver),
                updated_at=upd,
            )

    def upsert_bitemporal_fact(self, fact: MemoryFact) -> Tuple[MemoryFact, int]:
        from uuid import UUID
        from sqlalchemy import update
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from .db import tx_context_session
        from .models import UserMemoryFactORM

        ent = fact.entity_key.strip().lower()
        pred = fact.predicate.strip().upper()
        val = fact.fact_value.strip()
        t_uuid = UUID(fact.tenant_id)
        u_uuid = UUID(fact.user_id)
        sm_uuid = UUID(fact.source_message_id)

        with tx_context_session(self.session_factory, fact.tenant_id, fact.user_id) as session:
            inv_res = session.execute(
                update(UserMemoryFactORM)
                .where(
                    UserMemoryFactORM.tenant_id == t_uuid,
                    UserMemoryFactORM.user_id == u_uuid,
                    UserMemoryFactORM.entity_key == ent,
                    UserMemoryFactORM.predicate == pred,
                    UserMemoryFactORM.valid_to.is_(None),
                    UserMemoryFactORM.source_message_id != sm_uuid,
                )
                .values(valid_to=fact.valid_from)
            )
            invalidated = inv_res.rowcount or 0

            ins = (
                pg_insert(UserMemoryFactORM)
                .values(
                    tenant_id=t_uuid,
                    fact_id=UUID(fact.fact_id),
                    user_id=u_uuid,
                    entity_key=ent,
                    predicate=pred,
                    fact_value=val,
                    fact_text=fact.fact_text,
                    embedding=fact.embedding,
                    importance=fact.importance,
                    valid_from=fact.valid_from,
                    valid_to=fact.valid_to,
                    ingested_at=fact.ingested_at,
                    source_message_id=sm_uuid,
                    source_conversation_id=UUID(fact.source_conversation_id),
                    provenance=fact.provenance,
                )
                .on_conflict_do_nothing(
                    index_elements=["tenant_id", "source_message_id", "entity_key", "predicate", "fact_value"]
                )
            )
            session.execute(ins)
        return fact.model_copy(update={"entity_key": ent, "predicate": pred, "fact_value": val}), invalidated

    def search_facts_vec(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[Tuple[MemoryFact, float]]:
        from uuid import UUID
        from sqlalchemy import or_, select
        from .db import tx_context_session
        from .models import UserMemoryFactORM

        dist_expr = UserMemoryFactORM.embedding.cosine_distance(query_embedding)
        sim_expr = (1.0 - dist_expr).label("similarity")

        with tx_context_session(self.session_factory, tenant_id, user_id, hnsw_iterative=True) as session:
            q = select(UserMemoryFactORM, sim_expr).where(
                UserMemoryFactORM.tenant_id == UUID(tenant_id),
                UserMemoryFactORM.user_id == UUID(user_id),
            )
            if as_of is None:
                q = q.where(UserMemoryFactORM.valid_to.is_(None))
            else:
                q = q.where(
                    UserMemoryFactORM.valid_from <= as_of,
                    or_(UserMemoryFactORM.valid_to.is_(None), UserMemoryFactORM.valid_to > as_of),
                )
            q = q.order_by(dist_expr).limit(limit)
            return [(self._orm_to_fact(row[0]), float(row[1])) for row in session.execute(q).all()]

    def search_facts_kv(
        self,
        tenant_id: str,
        user_id: str,
        entities: List[str],
        as_of: Optional[datetime] = None,
        limit: int = 20,
    ) -> List[MemoryFact]:
        from uuid import UUID
        from sqlalchemy import or_, select
        from .db import tx_context_session
        from .models import UserMemoryFactORM

        targets = [e.strip().lower() for e in entities if e and e.strip()]
        if not targets:
            return []
        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            q = select(UserMemoryFactORM).where(
                UserMemoryFactORM.tenant_id == UUID(tenant_id),
                UserMemoryFactORM.user_id == UUID(user_id),
                UserMemoryFactORM.entity_key.in_(targets),
            )
            if as_of is None:
                q = q.where(UserMemoryFactORM.valid_to.is_(None))
            else:
                q = q.where(
                    UserMemoryFactORM.valid_from <= as_of,
                    or_(UserMemoryFactORM.valid_to.is_(None), UserMemoryFactORM.valid_to > as_of),
                )
            q = q.order_by(UserMemoryFactORM.valid_from.desc()).limit(limit)
            return [self._orm_to_fact(r) for r in session.scalars(q).all()]

    def erase_all_user_memory(self, tenant_id: str, user_id: str) -> Dict[str, int]:
        from uuid import UUID
        from sqlalchemy import delete
        from .db import tx_context_session
        from .models import (
            ConversationORM,
            MessageORM,
            UserMemoryDiaryORM,
            UserMemoryFactORM,
        )

        t_uuid, u_uuid = UUID(tenant_id), UUID(user_id)
        counts: Dict[str, int] = {}
        with tx_context_session(self.session_factory, tenant_id, user_id) as session:
            for model, key in (
                (UserMemoryFactORM, "facts_deleted"),
                (UserMemoryDiaryORM, "diary_blocks_deleted"),
                (MessageORM, "messages_deleted"),
                (ConversationORM, "conversations_deleted"),
            ):
                res = session.execute(
                    delete(model).where(model.tenant_id == t_uuid, model.user_id == u_uuid)
                )
                counts[key] = res.rowcount or 0
        return counts


_store_lock = threading.Lock()
_store_singleton: Optional[MemoryStoreProtocol] = None


def get_memory_store() -> MemoryStoreProtocol:
    """Return configured PostgresMemoryStore (if SUPABASE_DB_URL set) else InMemoryMemoryStore."""
    global _store_singleton
    with _store_lock:
        if _store_singleton is not None:
            return _store_singleton
        db_url = Config.SUPABASE_DB_URL
        if db_url:
            try:
                _store_singleton = PostgresMemoryStore(db_url)
                return _store_singleton
            except Exception as exc:
                logger.warning("PostgresMemoryStore unavailable (%s); using InMemoryMemoryStore.", exc)
        _store_singleton = InMemoryMemoryStore()
        return _store_singleton
