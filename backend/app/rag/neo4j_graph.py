"""
Neo4j AuraDB Cloud / Bolt GraphRAG Store & Multi-Hop Cypher Retriever.

Schema (isolated per user_id):
  (:Document {doc_key, user_id, filename})
  (:Chunk {chunk_key, user_id, filename, chunk_index, content})
  (:Entity {entity_key, user_id, name})

Relationships:
  (:Document)-[:HAS_CHUNK]->(:Chunk)
  (:Chunk)-[:NEXT_CHUNK]->(:Chunk)
  (:Chunk)-[:MENTIONS]->(:Entity)
  (:Entity)-[:CO_OCCURS {filename, weight}]->(:Entity)
"""
from __future__ import annotations

import logging
import os
import re
import threading
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..config import Config

logger = logging.getLogger(__name__)

_driver_lock = threading.Lock()
_neo4j_driver: Any = None
_neo4j_driver_uri: Optional[str] = None
_constraints_ensured = False


def _resolve_neo4j_creds() -> Tuple[Optional[str], str, Optional[str], str]:
    uri = Config.NEO4J_URI or os.getenv("NEO4J_URI")
    user = Config.NEO4J_USERNAME or os.getenv("NEO4J_USERNAME") or "neo4j"
    pwd = Config.NEO4J_PASSWORD or os.getenv("NEO4J_PASSWORD")
    db = Config.NEO4J_DATABASE or os.getenv("NEO4J_DATABASE") or "neo4j"
    return (uri.strip() if uri else None, user.strip(), pwd.strip() if pwd else None, db.strip())


def is_neo4j_available() -> bool:
    uri, _, pwd, _ = _resolve_neo4j_creds()
    return bool(uri and pwd)


def get_neo4j_driver() -> Any:
    """Return a cached Neo4j Bolt/AuraDB driver, or None if unconfigured/unavailable."""
    global _neo4j_driver, _neo4j_driver_uri, _constraints_ensured
    uri, user, pwd, db = _resolve_neo4j_creds()
    if not uri or not pwd:
        return None

    with _driver_lock:
        if _neo4j_driver is not None and _neo4j_driver_uri == uri:
            return _neo4j_driver

        if _neo4j_driver is not None:
            try:
                _neo4j_driver.close()
            except Exception:
                pass
            _neo4j_driver = None
            _constraints_ensured = False

        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                uri,
                auth=(user, pwd),
                connection_timeout=8.0,
                max_connection_lifetime=1800,
            )
            _neo4j_driver = driver
            _neo4j_driver_uri = uri
            if not _constraints_ensured:
                _ensure_constraints(driver, db)
                _constraints_ensured = True
            return _neo4j_driver
        except Exception as exc:
            logger.warning("Failed to initialize Neo4j driver (%s): %s", uri, exc)
            return None


def close_neo4j_driver() -> None:
    global _neo4j_driver, _neo4j_driver_uri, _constraints_ensured
    with _driver_lock:
        if _neo4j_driver is not None:
            try:
                _neo4j_driver.close()
            except Exception:
                pass
        _neo4j_driver = None
        _neo4j_driver_uri = None
        _constraints_ensured = False


def _ensure_constraints(driver: Any, database: str) -> None:
    statements = [
        "CREATE CONSTRAINT doc_key_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_key IS UNIQUE",
        "CREATE CONSTRAINT chunk_key_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_key IS UNIQUE",
        "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_key IS UNIQUE",
        "CREATE INDEX chunk_user_file_idx IF NOT EXISTS FOR (c:Chunk) ON (c.user_id, c.filename)",
    ]
    try:
        with driver.session(database=database) as session:
            for stmt in statements:
                session.run(stmt)
    except Exception as exc:
        logger.debug("Neo4j constraint setup skipped: %s", exc)


def _extract_entities(text: str) -> List[str]:
    from .graph_rag import extract_salient_entities

    return sorted(extract_salient_entities(text))


def ingest_document_graph(
    user_id: str,
    filename: str,
    chunks: Sequence[Union[str, Dict[str, Any]]],
    driver: Any = None,
) -> int:
    """
    Ingest document chunks and extracted entities/co-occurrence edges into Neo4j AuraDB.
    Returns number of chunks ingested, or 0 if Neo4j is unconfigured or paused.
    """
    if not chunks:
        return 0

    active_driver = driver or get_neo4j_driver()
    if active_driver is None:
        return 0

    _, _, _, db = _resolve_neo4j_creds()
    doc_key = f"{user_id}::{filename}"

    rows: List[Dict[str, Any]] = []
    pair_counts: Dict[Tuple[str, str], int] = {}
    seq_links: List[Dict[str, str]] = []

    for idx, item in enumerate(chunks):
        if isinstance(item, dict):
            chunk_index = int(item.get("chunk_index", idx))
            content = str(item.get("content") or item.get("chunk_text") or "")
        else:
            chunk_index = idx
            content = str(item or "")
        if not content.strip():
            continue

        entities = _extract_entities(content)[:25]
        chunk_key = f"{user_id}::{filename}::{chunk_index}"
        rows.append(
            {
                "chunk_key": chunk_key,
                "chunk_index": chunk_index,
                "content": content,
                "entities": entities,
            }
        )

        # Bounded entity co-occurrence pairs inside this chunk
        for e1, e2 in list(combinations(entities[:12], 2))[:20]:
            k1 = f"{user_id}::{e1}"
            k2 = f"{user_id}::{e2}"
            if k1 > k2:
                k1, k2 = k2, k1
            pair_counts[(k1, k2)] = pair_counts.get((k1, k2), 0) + 1

    rows.sort(key=lambda r: r["chunk_index"])
    for i in range(len(rows) - 1):
        seq_links.append({"from_key": rows[i]["chunk_key"], "to_key": rows[i + 1]["chunk_key"]})

    pair_rows = [
        {"k1": k1, "k2": k2, "weight": w}
        for (k1, k2), w in list(pair_counts.items())[:400]
    ]

    cypher_nodes = """
    MERGE (d:Document {doc_key: $doc_key})
    SET d.user_id = $user_id, d.filename = $filename
    WITH d
    UNWIND $rows AS row
    MERGE (c:Chunk {chunk_key: row.chunk_key})
    SET c.user_id = $user_id,
        c.filename = $filename,
        c.chunk_index = row.chunk_index,
        c.content = row.content
    MERGE (d)-[:HAS_CHUNK]->(c)
    FOREACH (ent IN row.entities |
        MERGE (e:Entity {entity_key: $user_id + '::' + ent})
        SET e.name = ent, e.user_id = $user_id
        MERGE (c)-[:MENTIONS]->(e)
    )
    """

    cypher_seq = """
    UNWIND $seq_links AS link
    MATCH (c1:Chunk {chunk_key: link.from_key})
    MATCH (c2:Chunk {chunk_key: link.to_key})
    MERGE (c1)-[:NEXT_CHUNK]->(c2)
    """

    cypher_pairs = """
    UNWIND $pair_rows AS p
    MATCH (e1:Entity {entity_key: p.k1})
    MATCH (e2:Entity {entity_key: p.k2})
    MERGE (e1)-[r:CO_OCCURS {filename: $filename}]->(e2)
    ON CREATE SET r.weight = p.weight
    ON MATCH SET r.weight = coalesce(r.weight, 0) + p.weight
    """

    try:
        with active_driver.session(database=db) as session:
            session.run(
                cypher_nodes,
                doc_key=doc_key,
                user_id=user_id,
                filename=filename,
                rows=rows,
            )
            if seq_links:
                session.run(cypher_seq, seq_links=seq_links)
            if pair_rows:
                session.run(cypher_pairs, filename=filename, pair_rows=pair_rows)
        print(f"[Neo4j] GraphRAG ingested {len(rows)} chunks, {len(pair_rows)} entity links for '{filename}'", flush=True)
        return len(rows)
    except Exception as exc:
        logger.warning("Neo4j graph ingestion failed (falling back safely to Supabase-only): %s", exc)
        return 0


def ingest_typed_triples(
    user_id: str,
    filename: str,
    chunk_index: int,
    entities: List[Dict[str, Any]],
    triples: List[Dict[str, Any]],
    ontology_version: int = 1,
    driver: Any = None,
) -> int:
    """
    Enrich Neo4j with ontology-validated Entity types and typed [:RELATED_TO] triples
    for a specific chunk. Never accepts raw unvalidated Cypher labels.
    """
    active_driver = driver or get_neo4j_driver()
    if active_driver is None or (not entities and not triples):
        return 0

    _, _, _, db = _resolve_neo4j_creds()
    chunk_key = f"{user_id}::{filename}::{int(chunk_index)}"

    cypher_entities = """
    MATCH (c:Chunk {chunk_key: $chunk_key})
    UNWIND $entities AS ent
    MERGE (e:Entity {entity_key: $user_id + '::' + ent.name})
    SET e.name = ent.name,
        e.user_id = $user_id,
        e.entity_type = ent.entity_type,
        e.ontology_version = $ontology_version
    MERGE (c)-[:MENTIONS]->(e)
    """

    cypher_triples = """
    UNWIND $triples AS tr
    MERGE (s:Entity {entity_key: $user_id + '::' + tr.subject})
    SET s.name = tr.subject,
        s.user_id = $user_id,
        s.entity_type = coalesce(s.entity_type, tr.subject_type),
        s.ontology_version = $ontology_version
    MERGE (o:Entity {entity_key: $user_id + '::' + tr.object})
    SET o.name = tr.object,
        o.user_id = $user_id,
        o.entity_type = coalesce(o.entity_type, tr.object_type),
        o.ontology_version = $ontology_version
    MERGE (s)-[r:RELATED_TO {
        rel_type: tr.rel_type,
        filename: $filename,
        chunk_index: $chunk_index
    }]->(o)
    SET r.confidence = tr.confidence,
        r.ontology_version = $ontology_version
    """

    try:
        with active_driver.session(database=db) as session:
            if entities:
                session.run(
                    cypher_entities,
                    chunk_key=chunk_key,
                    user_id=user_id,
                    entities=entities,
                    ontology_version=ontology_version,
                )
            if triples:
                session.run(
                    cypher_triples,
                    user_id=user_id,
                    filename=filename,
                    chunk_index=int(chunk_index),
                    triples=triples,
                    ontology_version=ontology_version,
                )
        return len(triples)
    except Exception as exc:
        logger.warning("Neo4j typed triple ingestion warning: %s", exc)
        return 0


def delete_document_graph(
    user_id: str,
    filename: Optional[str] = None,
    driver: Any = None,
) -> bool:
    """Remove Document, Chunk, and orphaned Entity nodes for a user/filename from Neo4j."""
    active_driver = driver or get_neo4j_driver()
    if active_driver is None:
        return False

    _, _, _, db = _resolve_neo4j_creds()

    try:
        with active_driver.session(database=db) as session:
            if filename:
                session.run(
                    """
                    MATCH (d:Document {doc_key: $doc_key})
                    OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                    DETACH DELETE c, d
                    """,
                    doc_key=f"{user_id}::{filename}",
                )
            else:
                session.run(
                    """
                    MATCH (d:Document {user_id: $user_id})
                    OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                    DETACH DELETE c, d
                    """,
                    user_id=user_id,
                )

            # Prune orphaned entities that have no remaining MENTIONS edges
            session.run(
                """
                MATCH (e:Entity {user_id: $user_id})
                WHERE NOT (:Chunk)-[:MENTIONS]->(e)
                DETACH DELETE e
                """,
                user_id=user_id,
            )
        return True
    except Exception as exc:
        logger.warning("Neo4j graph deletion warning: %s", exc)
        return False


def query_neo4j_graph(
    question: str,
    user_id: str,
    seed_chunks: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 8,
    filename: Optional[str] = None,
    max_hub_degree: int = 30,
    driver: Any = None,
) -> List[Dict[str, Any]]:
    """
    Execute 2-hop Neo4j Cypher GraphRAG retrieval starting from query entities
    and hybrid vector/BM25 seed chunks.
    """
    active_driver = driver or get_neo4j_driver()
    if active_driver is None:
        return []

    _, _, _, db = _resolve_neo4j_creds()
    query_entities = _extract_entities(question)[:15]
    query_entity_keys = [f"{user_id}::{e}" for e in query_entities]
    query_tokens = [tok.lower() for tok in re.findall(r"[a-zA-Z0-9_]{3,}", question or "")][:15]

    seed_keys: List[str] = []
    seed_score_map: Dict[str, float] = {}
    for rank, s in enumerate(seed_chunks or []):
        c_idx = s.get("chunk_index")
        fname = s.get("filename") or filename
        if c_idx is not None and fname:
            ck = f"{user_id}::{fname}::{int(c_idx)}"
            seed_keys.append(ck)
            base_s = float(s.get("score", s.get("similarity", 0.5)) or 0.5)
            seed_score_map[ck] = base_s + 1.0 / (rank + 2)

    if not query_entity_keys and not seed_keys:
        return []

    # Multi-hop Cypher retrieval:
    #   Path A (seeds + direct query-entity matches): base relevance
    #   Path B (1-hop shared-entity bridging): seed -[:MENTIONS]-> e <-[:MENTIONS]- neighbor
    #   Path C (2-hop CO_OCCURS entity expansion): seed -[:MENTIONS]-> e1 -[:CO_OCCURS]- e2 <-[:MENTIONS]- neighbor
    cypher = """
    MATCH (seed:Chunk)
    WHERE seed.user_id = $user_id
      AND ($filename IS NULL OR seed.filename = $filename)
      AND (
          seed.chunk_key IN $seed_keys
          OR EXISTS {
              MATCH (seed)-[:MENTIONS]->(qe:Entity)
              WHERE qe.entity_key IN $query_entity_keys
          }
      )

    WITH collect(DISTINCT seed) AS seeds
    UNWIND seeds AS s
    OPTIONAL MATCH (s)-[:MENTIONS]->(e1:Entity)
    WHERE count { (e1)<-[:MENTIONS]-() } <= $max_hub_degree

    OPTIONAL MATCH (e1)<-[:MENTIONS]-(n1:Chunk)
    WHERE n1.user_id = $user_id
      AND ($filename IS NULL OR n1.filename = $filename)

    OPTIONAL MATCH (e1)-[:CO_OCCURS|RELATED_TO]-(e2:Entity)<-[:MENTIONS]-(n2:Chunk)
    WHERE count { (e2)<-[:MENTIONS]-() } <= $max_hub_degree
      AND n2.user_id = $user_id
      AND ($filename IS NULL OR n2.filename = $filename)

    WITH seeds,
         collect(DISTINCT {chunk: s, hop: 0}) +
         collect(DISTINCT {chunk: n1, hop: 1}) +
         collect(DISTINCT {chunk: n2, hop: 2}) AS raw_hits
    UNWIND raw_hits AS hit
    WITH hit.chunk AS c, min(hit.hop) AS min_hop, count(*) AS path_hits
    WHERE c IS NOT NULL
    OPTIONAL MATCH (c)-[:MENTIONS]->(ce:Entity)
    OPTIONAL MATCH (ce)-[rel:RELATED_TO]->(target:Entity)
    WHERE rel.filename = c.filename
    WITH c, min_hop, path_hits,
         collect(DISTINCT ce.name)[0..8] AS entities,
         collect(DISTINCT ce.name + ' -[' + rel.rel_type + ']-> ' + target.name)[0..6] AS typed_relations
    RETURN c.chunk_key AS chunk_key,
           c.filename AS filename,
           c.chunk_index AS chunk_index,
           c.content AS content,
           min_hop AS min_hop,
           path_hits AS path_hits,
           entities AS entities,
           typed_relations AS typed_relations
    LIMIT $candidate_limit
    """

    try:
        with active_driver.session(database=db) as session:
            records = list(
                session.run(
                    cypher,
                    user_id=user_id,
                    filename=filename,
                    seed_keys=seed_keys,
                    query_entity_keys=query_entity_keys,
                    max_hub_degree=max_hub_degree,
                    candidate_limit=max(top_k * 4, 24),
                )
            )
    except Exception as exc:
        logger.warning("Neo4j Cypher query failed (falling back to in-memory LazyGraphRAG): %s", exc)
        return []

    if not records:
        return []

    scored: List[Dict[str, Any]] = []
    query_ent_set = set(query_entities)
    for rec in records:
        ck = rec.get("chunk_key", "")
        content = rec.get("content", "")
        min_hop = int(rec.get("min_hop", 2))
        path_hits = int(rec.get("path_hits", 1))
        entities = list(rec.get("entities") or [])
        typed_relations = [r for r in (rec.get("typed_relations") or []) if r]

        hop_score = {0: 0.75, 1: 0.50, 2: 0.30}.get(min_hop, 0.20)
        seed_bonus = seed_score_map.get(ck, 0.0)
        ent_overlap = 0.25 * len(set(entities) & query_ent_set)
        content_low = content.lower()
        kw_bonus = min(0.35, 0.07 * sum(1 for t in query_tokens if t in content_low))
        path_bonus = min(0.40, 0.08 * path_hits)

        total_score = hop_score + seed_bonus + ent_overlap + kw_bonus + path_bonus
        scored.append(
            {
                "content": content,
                "filename": rec.get("filename", filename or "Document.pdf"),
                "chunk_index": rec.get("chunk_index"),
                "score": float(total_score),
                "similarity": min(float(total_score), 1.0),
                "source_type": "PDF Document",
                "retrieval_type": "neo4j_graph_rag",
                "graph_entities": entities,
                "typed_relations": typed_relations,
                "min_hop": min_hop,
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]
