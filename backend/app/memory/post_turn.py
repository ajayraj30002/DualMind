"""
Async Post-Turn Pipeline (Off the Hot Streaming Path).

Executes after a turn finishes (completely skipped when `is_incognito = true`):
  1. Embed completed non-incognito user/assistant turns for `conversation_search`.
  2. Run Epoch Watermark Auto-Compaction if verbatim tail exceeds High Watermark.
  3. Provenance-Gated Bi-Temporal Fact Extraction (Anti-Poisoning):
       - Accepts ONLY trusted `user` messages and `confirmed_action` items.
       - Strips/excludes all untrusted RAG chunks, PDF text, web search results,
         and external tool outputs so indirect prompt injections cannot poison
         `user_memory_facts` or Neo4j `:FACT` edges.
       - Commits idempotently with bi-temporal soft invalidation across Supabase + Neo4j.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ..config import Config
from ..services.model_service import model_service
from .context_assembler import ContextAssembler
from .embeddings import embed_memory_text
from .neo4j_memory import upsert_bitemporal_fact as neo4j_upsert_fact
from .schemas import (
    ContentBlock,
    ExtractedFactCandidate,
    MemoryFact,
    MemoryMessage,
    MessageRole,
)
from .store import MemoryStoreProtocol, get_memory_store

logger = logging.getLogger(__name__)

# Defensive marker stripping if any untrusted retrieved block was attached to a prompt
_UNTRUSTED_SECTION_RE = re.compile(
    r"(\[On-Demand Retrieved Evidence\].*|FROM UPLOADED DOCUMENT\(S\):.*|FROM WEB SEARCH:.*|ADDITIONAL WEB INFO:.*)",
    re.DOTALL | re.IGNORECASE,
)


def extract_trusted_text_only(messages: List[MemoryMessage]) -> List[Dict[str, Any]]:
    """
    Anti-Poisoning Filter:
    Keep ONLY trusted user turns and explicitly confirmed actions (`confirmed_action`).
    Strictly discard `tool` messages, `tool_result` blocks, `assistant` speculation,
    and any retrieved RAG/PDF/web snippets.
    """
    trusted: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == MessageRole.TOOL:
            continue
        is_confirmed_action = bool(
            (m.routing_meta or {}).get("provenance") == "confirmed_action"
        )
        if m.role != MessageRole.USER and not is_confirmed_action:
            continue

        # Collect ONLY plain text blocks (never tool_result / citations / ats_card)
        text_parts: List[str] = []
        if m.content_blocks:
            for b in m.content_blocks:
                if b.type == "text" and b.text:
                    text_parts.append(b.text)
        elif m.plain_text:
            text_parts.append(m.plain_text)

        raw_txt = "\n".join(text_parts).strip()
        clean_txt = _UNTRUSTED_SECTION_RE.sub("", raw_txt).strip()
        if not clean_txt:
            continue

        trusted.append(
            {
                "message_id": m.message_id,
                "conversation_id": m.conversation_id,
                "text": clean_txt,
                "created_at": m.created_at,
                "provenance": "confirmed_action" if is_confirmed_action else "user_turn",
            }
        )
    return trusted


def _default_extract_facts_llm(trusted_text: str, reference_ts: datetime) -> List[ExtractedFactCandidate]:
    try:
        from ..rag.hybrid import _call_unified_llm
    except Exception:
        return []

    fast_model = model_service.resolve_background_model()
    prompt = f"""Extract durable personal, project, preference, or team facts stated directly by the user.
Ignore transient chitchat or hypothetical questions.
If the user mentions a change (e.g., "I moved from Berlin to Lisbon"), extract ONLY the new active state ("user", "LIVES_IN", "Lisbon") with `valid_from` set to "{reference_ts.isoformat()}".

User message:
\"\"\"
{trusted_text[:2000]}
\"\"\"

Return ONLY valid JSON array:
[
  {{
    "entity_key": "user",
    "predicate": "LIVES_IN",
    "fact_value": "Lisbon",
    "fact_text": "User lives in Lisbon",
    "importance": 0.8,
    "confidence": 0.95,
    "valid_from": null
  }}
]"""

    try:
        from ..services.groq_service import groq_service

        raw = None
        if groq_service.is_configured():
            raw = groq_service.call_groq_small(
                system_prompt="You are a strict JSON personal fact extractor. Output ONLY a JSON array.",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=400,
                timeout=6.0,
            )
        if not raw:
            if getattr(Config, "GEMINI_TIER_MODE", "free") == "free" and model_service.is_model_deprioritized(fast_model):
                return []
            raw = _call_unified_llm(
                system_prompt="You are a strict JSON personal fact extractor. Output ONLY a JSON array.",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=400,
                model=fast_model,
            )
        cleaned = raw.replace("```json", "").replace("```", "").strip()
        items = json.loads(cleaned)
        if not isinstance(items, list):
            return []
        return [ExtractedFactCandidate.model_validate(item) for item in items[:10]]
    except Exception as exc:
        logger.debug("Post-turn fact extraction skipped (%s)", exc)
        return []


def run_post_turn_pipeline(
    tenant_id: str,
    user_id: str,
    conversation_id: str,
    new_messages: List[MemoryMessage],
    *,
    store: Optional[MemoryStoreProtocol] = None,
    neo4j_driver: Any = None,
    fact_extractor_fn: Optional[Callable[[str, datetime], List[ExtractedFactCandidate]]] = None,
    summarizer_fn: Optional[Callable[[str, str], str]] = None,
    high_watermark_tokens: Optional[int] = None,
    low_watermark_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute post-turn embedding, compaction check, and provenance-gated fact ingestion.
    No-ops completely when the conversation is incognito.
    """
    mem = store or get_memory_store()
    conv = mem.get_conversation(tenant_id, user_id, conversation_id)
    if conv is None or conv.is_incognito:
        return {"skipped": "incognito_or_missing", "facts_committed": 0, "embedded": 0}

    embedded_count = 0
    for msg in new_messages:
        if msg.role in (MessageRole.USER, MessageRole.ASSISTANT) and msg.plain_text and not msg.embedding:
            emb = embed_memory_text(msg.plain_text)
            mem.update_message_embedding(tenant_id, user_id, msg.message_id, emb)
            embedded_count += 1

    # Step 2: Epoch Watermark Compaction Check
    assembler = ContextAssembler(
        store=mem,
        high_watermark_tokens=high_watermark_tokens,
        low_watermark_tokens=low_watermark_tokens,
    )
    compaction = assembler.compact_conversation_if_needed(
        tenant_id=tenant_id,
        user_id=user_id,
        conversation_id=conversation_id,
        summarizer_fn=summarizer_fn,
    )

    # Step 3: Anti-Poisoning Provenance Filter -> Fact Extraction -> Bi-Temporal Upsert
    trusted_items = extract_trusted_text_only(new_messages)
    extractor = fact_extractor_fn or _default_extract_facts_llm

    facts_committed = 0
    facts_invalidated = 0

    for item in trusted_items:
        candidates = extractor(item["text"], item["created_at"])
        for cand in candidates:
            vf = cand.valid_from or item["created_at"] or datetime.now(timezone.utc)
            if vf.tzinfo is None:
                vf = vf.replace(tzinfo=timezone.utc)
            fact_emb = embed_memory_text(cand.fact_text)
            fact = MemoryFact(
                tenant_id=tenant_id,
                user_id=user_id,
                entity_key=cand.entity_key.strip().lower(),
                predicate=cand.predicate.strip().upper(),
                fact_value=cand.fact_value.strip(),
                fact_text=cand.fact_text.strip(),
                embedding=fact_emb,
                importance=cand.importance,
                confidence=cand.confidence,
                valid_from=vf,
                valid_to=None,
                source_message_id=item["message_id"],
                source_conversation_id=item["conversation_id"],
                provenance=item["provenance"],
            )
            stored_fact, inv_count = mem.upsert_bitemporal_fact(fact)
            facts_committed += 1
            facts_invalidated += inv_count

            neo4j_upsert_fact(
                tenant_id=tenant_id,
                user_id=user_id,
                fact_id=stored_fact.fact_id,
                subject=stored_fact.entity_key,
                predicate=stored_fact.predicate,
                obj=stored_fact.fact_value,
                source_message_id=stored_fact.source_message_id,
                importance=stored_fact.importance,
                confidence=stored_fact.confidence,
                valid_from=stored_fact.valid_from,
                driver=neo4j_driver,
            )

    if facts_committed > 0:
        from ..cache import get_cache_manager

        get_cache_manager().invalidate_user(user_id)

    return {
        "embedded": embedded_count,
        "compacted": compaction.compacted,
        "evicted_count": compaction.evicted_count,
        "facts_committed": facts_committed,
        "facts_invalidated": facts_invalidated,
    }
