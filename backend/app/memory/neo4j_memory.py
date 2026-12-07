"""
Bi-Temporal User Personal Knowledge Graph in Neo4j AuraDB.

Strictly separated from Document/PDF GraphRAG (:Document, :Chunk, :Entity, :RELATED_TO):
  - Nodes: (:MemoryEntity {tenant_id, user_id, canonical_name})
  - Edges: [:FACT {fact_id, tenant_id, user_id, predicate, valid_from, valid_to,
                   ingested_at, source_message_id, importance, confidence}]
"""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from ..config import Config

logger = logging.getLogger(__name__)

_mem_driver_lock = threading.Lock()
_mem_driver: Any = None
_mem_driver_uri: Optional[str] = None
_mem_constraints_ensured = False
_circuit_open_until: float = 0.0
_CIRCUIT_COOLDOWN_SECS = 60.0


def _resolve_creds() -> Tuple[Optional[str], str, Optional[str], str]:
    uri = Config.NEO4J_URI or os.getenv("NEO4J_URI")
    user = Config.NEO4J_USERNAME or os.getenv("NEO4J_USERNAME") or "neo4j"
    pwd = Config.NEO4J_PASSWORD or os.getenv("NEO4J_PASSWORD")
    db = Config.NEO4J_DATABASE or os.getenv("NEO4J_DATABASE") or "neo4j"
    return (uri.strip() if uri else None, user.strip(), pwd.strip() if pwd else None, db.strip())


def is_memory_neo4j_configured() -> bool:
    uri, _, pwd, _ = _resolve_creds()
    return bool(uri and pwd)


def _ensure_memory_indexes(driver: Any, database: str) -> None:
    stmts = [
        "CREATE INDEX mem_entity_iso IF NOT EXISTS FOR (e:MemoryEntity) ON (e.tenant_id, e.user_id, e.canonical_name)",
        "CREATE INDEX mem_fact_iso IF NOT EXISTS FOR ()-[r:FACT]-() ON (r.tenant_id, r.user_id, r.valid_to)",
    ]
    try:
        with driver.session(database=database) as session:
            for stmt in stmts:
                session.run(stmt)
    except Exception as exc:
        logger.debug("Neo4j memory index setup skipped: %s", exc)


def get_memory_neo4j_driver() -> Any:
    global _mem_driver, _mem_driver_uri, _mem_constraints_ensured, _circuit_open_until
    if time.monotonic() < _circuit_open_until:
        return None
    uri, user, pwd, db = _resolve_creds()
    if not uri or not pwd:
        return None

    with _mem_driver_lock:
        if _mem_driver is not None and _mem_driver_uri == uri:
            return _mem_driver
        if _mem_driver is not None:
            try:
                _mem_driver.close()
            except Exception:
                pass
            _mem_driver = None
            _mem_constraints_ensured = False

        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                uri,
                auth=(user, pwd),
                connection_timeout=2.5,
                max_connection_lifetime=1800,
            )
            _mem_driver = driver
            _mem_driver_uri = uri
            if not _mem_constraints_ensured:
                _ensure_memory_indexes(driver, db)
                _mem_constraints_ensured = True
            return _mem_driver
        except Exception as exc:
            _circuit_open_until = time.monotonic() + _CIRCUIT_COOLDOWN_SECS
            logger.warning("Neo4j memory driver unavailable (%s); circuit open 60s.", exc)
            return None


def upsert_bitemporal_fact(
    tenant_id: str,
    user_id: str,
    fact_id: str,
    subject: str,
    predicate: str,
    obj: str,
    source_message_id: str,
    importance: float = 0.6,
    confidence: float = 0.9,
    valid_from: Optional[datetime] = None,
    driver: Any = None,
) -> bool:
    """
    Bi-temporal soft invalidation Cypher transaction:
      1. Match active (s)-[:FACT {predicate, valid_to: null}]->(old_o) for (tenant_id, user_id).
      2. Set r.valid_to = datetime($valid_from) without deleting/overwriting history.
      3. Merge target :MemoryEntity and create the new active :FACT edge with valid_to = null.
    """
    global _circuit_open_until
    active_driver = driver or get_memory_neo4j_driver()
    if active_driver is None:
        return False

    _, _, _, db = _resolve_creds()
    now_dt = datetime.now(timezone.utc)
    vf_dt = valid_from or now_dt
    subj_norm = (subject or "").strip().lower()
    obj_norm = (obj or "").strip().lower()
    pred_norm = (predicate or "").strip().upper()

    if not subj_norm or not obj_norm or not pred_norm:
        return False

    # Step 1: Soft-invalidate any contradicting active edge for (subject, predicate)
    cypher_invalidate = """
    MATCH (s:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id, canonical_name: $subj})
          -[r:FACT {tenant_id: $tenant_id, user_id: $user_id, predicate: $predicate}]->(old_o:MemoryEntity)
    WHERE r.valid_to IS NULL AND r.source_message_id <> $source_message_id
    SET r.valid_to = datetime($valid_from)
    RETURN count(r) AS invalidated
    """

    # Step 2: Idempotently create new active bi-temporal edge
    cypher_create = """
    MERGE (s:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id, canonical_name: $subj})
    MERGE (o:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id, canonical_name: $obj})
    MERGE (s)-[r:FACT {
        fact_id: $fact_id,
        tenant_id: $tenant_id,
        user_id: $user_id
    }]->(o)
    ON CREATE SET
        r.predicate = $predicate,
        r.valid_from = datetime($valid_from),
        r.valid_to = null,
        r.ingested_at = datetime($ingested_at),
        r.source_message_id = $source_message_id,
        r.importance = $importance,
        r.confidence = $confidence
    RETURN r.fact_id AS fact_id
    """

    try:
        with active_driver.session(database=db) as session:
            session.run(
                cypher_invalidate,
                tenant_id=tenant_id,
                user_id=user_id,
                subj=subj_norm,
                predicate=pred_norm,
                valid_from=vf_dt.isoformat(),
                source_message_id=source_message_id,
            )
            session.run(
                cypher_create,
                tenant_id=tenant_id,
                user_id=user_id,
                fact_id=fact_id,
                subj=subj_norm,
                predicate=pred_norm,
                obj=obj_norm,
                valid_from=vf_dt.isoformat(),
                ingested_at=now_dt.isoformat(),
                source_message_id=source_message_id,
                importance=float(importance),
                confidence=float(confidence),
            )
        return True
    except Exception as exc:
        if driver is None:
            _circuit_open_until = time.monotonic() + _CIRCUIT_COOLDOWN_SECS
        logger.warning("Neo4j bi-temporal upsert warning: %s", exc)
        return False


def query_bitemporal_graph(
    tenant_id: str,
    user_id: str,
    anchor_entities: List[str],
    as_of: Optional[datetime] = None,
    limit: int = 12,
    driver: Any = None,
) -> List[Dict[str, Any]]:
    """
    Bounded 1–2 hop bi-temporal traversal strictly filtered by (tenant_id, user_id)
    and temporal snapshot window.
    """
    global _circuit_open_until
    active_driver = driver or get_memory_neo4j_driver()
    if active_driver is None or not anchor_entities:
        return []

    _, _, _, db = _resolve_creds()
    anchors = [e.strip().lower() for e in anchor_entities if e and e.strip()][:10]
    if not anchors:
        return []

    as_of_iso = as_of.isoformat() if as_of is not None else None

    cypher = """
    MATCH (s:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id})
    WHERE s.canonical_name IN $anchors
    MATCH (s)-[r:FACT {tenant_id: $tenant_id, user_id: $user_id}]->(o:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id})
    WHERE (
        ($as_of IS NULL AND r.valid_to IS NULL)
        OR ($as_of IS NOT NULL AND r.valid_from <= datetime($as_of) AND (r.valid_to IS NULL OR r.valid_to > datetime($as_of)))
    )
    OPTIONAL MATCH (o)-[r2:FACT {tenant_id: $tenant_id, user_id: $user_id}]->(o2:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id})
    WHERE (
        ($as_of IS NULL AND r2.valid_to IS NULL)
        OR ($as_of IS NOT NULL AND r2.valid_from <= datetime($as_of) AND (r2.valid_to IS NULL OR r2.valid_to > datetime($as_of)))
    )
    WITH collect({
        fact_id: r.fact_id,
        entity_key: s.canonical_name,
        predicate: r.predicate,
        fact_value: o.canonical_name,
        valid_from: toString(r.valid_from),
        valid_to: CASE WHEN r.valid_to IS NULL THEN null ELSE toString(r.valid_to) END,
        source_message_id: r.source_message_id,
        importance: coalesce(r.importance, 0.5),
        hop: 1
    }) + collect(CASE WHEN r2 IS NOT NULL THEN {
        fact_id: r2.fact_id,
        entity_key: o.canonical_name,
        predicate: r2.predicate,
        fact_value: o2.canonical_name,
        valid_from: toString(r2.valid_from),
        valid_to: CASE WHEN r2.valid_to IS NULL THEN null ELSE toString(r2.valid_to) END,
        source_message_id: r2.source_message_id,
        importance: coalesce(r2.importance, 0.5),
        hop: 2
    } ELSE null END) AS all_rows
    UNWIND all_rows AS row
    WITH row WHERE row IS NOT NULL AND row.fact_id IS NOT NULL
    RETURN DISTINCT row.fact_id AS fact_id,
           row.entity_key AS entity_key,
           row.predicate AS predicate,
           row.fact_value AS fact_value,
           row.valid_from AS valid_from,
           row.valid_to AS valid_to,
           row.source_message_id AS source_message_id,
           row.importance AS importance,
           row.hop AS hop
    LIMIT $limit
    """

    try:
        with active_driver.session(database=db) as session:
            records = list(
                session.run(
                    cypher,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    anchors=anchors,
                    as_of=as_of_iso,
                    limit=limit,
                )
            )
            return [dict(rec) for rec in records]
    except Exception as exc:
        if driver is None:
            _circuit_open_until = time.monotonic() + _CIRCUIT_COOLDOWN_SECS
        logger.warning("Neo4j bi-temporal query warning: %s", exc)
        return []


def erase_user_memory_graph(
    tenant_id: str,
    user_id: str,
    driver: Any = None,
) -> bool:
    """GDPR Right to Erasure: delete all user memory graph nodes & edges for (tenant_id, user_id)."""
    active_driver = driver or get_memory_neo4j_driver()
    if active_driver is None:
        return False

    _, _, _, db = _resolve_creds()
    cypher = """
    MATCH (n:MemoryEntity {tenant_id: $tenant_id, user_id: $user_id})
    DETACH DELETE n
    """
    try:
        with active_driver.session(database=db) as session:
            session.run(cypher, tenant_id=tenant_id, user_id=user_id)
        return True
    except Exception as exc:
        logger.warning("Neo4j GDPR erasure warning: %s", exc)
        return False
