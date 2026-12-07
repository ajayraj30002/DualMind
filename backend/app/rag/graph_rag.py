"""
Lightweight LazyGraphRAG / Multi-Hop Entity-Graph Retrieval over Document Chunks.

Designed for Hugging Face 16 GB RAM CPU Spaces without an external Neo4j/Graph DB:
  1. Fetches candidate chunks from Supabase (`document_chunks`) + semantic seeds.
  2. Extracts salient entities/concepts (capitalized terms, acronyms, section identifiers)
     and constructs a bipartite Chunk <-> Entity co-occurrence graph in memory.
  3. Performs 2-hop weighted traversal from query-matched seed chunks to surface
     cross-section bridging chunks for comparisons, dependencies, and synthesis.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,}){0,2}|[A-Z]{2,8}(?:-\d+)?)\b"
)
_STOP_ENTITIES = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "What", "Which", "With", "From", "Into", "About", "After", "Before",
    "Under", "Over", "Above", "Below", "Between", "During", "Within", "Across",
    "Against", "Among", "Without", "Through", "According", "Because", "While",
    "However", "Therefore", "Summary", "Section", "Chapter", "Table", "Figure",
    "Note", "Notes", "And", "For", "But", "Not",
}


def extract_salient_entities(text: str) -> Set[str]:
    """Extract normalized multi-word proper nouns, acronyms, and identifiers."""
    entities: Set[str] = set()
    for match in _ENTITY_RE.findall(text or ""):
        parts = match.strip().split()
        # Strip leading sentence-starter stop words (e.g., "Under Project Helios" -> "Project Helios")
        while parts and parts[0] in _STOP_ENTITIES:
            parts.pop(0)
        while parts and parts[-1] in _STOP_ENTITIES:
            parts.pop()
        if not parts:
            continue
        clean = " ".join(parts)
        if clean in _STOP_ENTITIES or len(clean) < 2:
            continue
        entities.add(clean.lower())
    return entities


def _fetch_all_chunks_for_graph(
    user_id: str,
    filename: Optional[str] = None,
    max_chunks: int = 120,
) -> List[Dict[str, Any]]:
    try:
        from ..vector_store import supabase as vs_supabase
    except ImportError:
        return []

    if vs_supabase is None:
        return []

    try:
        query = (
            vs_supabase.table("document_chunks")
            .select("filename,chunk_text,chunk_index")
            .eq("user_id", user_id)
        )
        if filename:
            query = query.eq("filename", filename)
        resp = query.order("chunk_index").limit(max_chunks).execute()
        rows = resp.data or []
        return [
            {
                "content": r.get("chunk_text", ""),
                "filename": r.get("filename", filename or "Document.pdf"),
                "chunk_index": r.get("chunk_index", idx),
                "score": 0.0,
                "source_type": "PDF Document",
            }
            for idx, r in enumerate(rows)
            if r.get("chunk_text")
        ]
    except Exception as exc:
        print(f"GraphRAG chunk fetch warning: {exc}")
        return []


def search_graph_rag(
    question: str,
    user_id: str,
    top_k: int = 8,
    filename: Optional[str] = None,
    seed_search_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Execute 2-hop GraphRAG retrieval:
      1. Primary: Neo4j AuraDB / Bolt Cypher 2-hop graph traversal (when configured & online)
      2. Fallback: In-memory LazyGraphRAG entity-bridging over Supabase chunks
    """
    if seed_search_fn is None:
        try:
            from .closed_domain import search_closed_domain as seed_search_fn
        except ImportError:
            seed_search_fn = lambda q, uid, top_k=5, filename=None: []

    seed_results = seed_search_fn(question, user_id, top_k=max(4, top_k // 2), filename=filename)

    # Try Neo4j AuraDB / Bolt graph retrieval first when configured
    try:
        from .neo4j_graph import is_neo4j_available, query_neo4j_graph

        if is_neo4j_available():
            neo4j_results = query_neo4j_graph(
                question=question,
                user_id=user_id,
                seed_chunks=seed_results,
                top_k=top_k,
                filename=filename,
            )
            if neo4j_results:
                return neo4j_results
    except Exception as exc:
        print(f"Neo4j GraphRAG fallback notice: {exc}")

    corpus_chunks = _fetch_all_chunks_for_graph(user_id, filename=filename)

    if not corpus_chunks:
        for r in seed_results:
            r["retrieval_type"] = "graph_rag"
        return seed_results[:top_k]

    # Index chunks by key
    def chunk_key(c: Dict[str, Any]) -> Tuple[str, Any, str]:
        return (c.get("filename", ""), c.get("chunk_index", ""), (c.get("content") or "")[:120])

    chunks_by_key: Dict[Tuple[str, Any, str], Dict[str, Any]] = {}
    entity_to_chunks: Dict[str, Set[Tuple[str, Any, str]]] = defaultdict(set)
    chunk_entities: Dict[Tuple[str, Any, str], Set[str]] = {}

    for c in corpus_chunks + seed_results:
        k = chunk_key(c)
        if k not in chunks_by_key:
            chunks_by_key[k] = dict(c)
        ents = extract_salient_entities(c.get("content", ""))
        chunk_entities[k] = ents
        for ent in ents:
            entity_to_chunks[ent].add(k)

    # Seed weights from direct hybrid retrieval + query entity overlap
    query_entities = extract_salient_entities(question)
    query_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", question)}

    scores: Dict[Tuple[str, Any, str], float] = defaultdict(float)
    seed_keys: List[Tuple[str, Any, str]] = []

    for rank, s in enumerate(seed_results):
        k = chunk_key(s)
        base_score = float(s.get("score", s.get("similarity", 0.5)) or 0.5)
        scores[k] += base_score + 1.0 / (rank + 2)
        seed_keys.append(k)

    for k, ents in chunk_entities.items():
        if query_entities:
            overlap = len(ents & query_entities)
            if overlap:
                scores[k] += 0.45 * overlap
        content_low = (chunks_by_key[k].get("content") or "").lower()
        kw_hits = sum(1 for tok in query_tokens if tok in content_low)
        if kw_hits:
            scores[k] += min(0.6, 0.1 * kw_hits)

    # 2-hop graph propagation via shared entities (down-weighting ultra-frequent entities)
    total_chunks = max(len(chunks_by_key), 1)
    frontier = seed_keys or [k for k, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:4]]

    for hop_weight, src_keys in ((0.45, frontier),):
        for sk in src_keys:
            src_score = max(scores.get(sk, 0.3), 0.3)
            for ent in chunk_entities.get(sk, set()):
                neighbors = entity_to_chunks.get(ent, set())
                # Skip overly generic entities appearing in >50% of chunks
                if len(neighbors) > max(3, int(0.5 * total_chunks)):
                    continue
                idf_weight = 1.0 / (1.0 + len(neighbors))
                for nk in neighbors:
                    if nk != sk:
                        scores[nk] += hop_weight * src_score * idf_weight

    ranked_keys = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    results: List[Dict[str, Any]] = []
    for k, graph_score in ranked_keys:
        if graph_score <= 0:
            continue
        item = dict(chunks_by_key[k])
        item["score"] = float(graph_score)
        item["similarity"] = min(float(graph_score), 1.0)
        item["retrieval_type"] = "graph_rag"
        item["graph_entities"] = sorted(chunk_entities.get(k, set()))[:8]
        results.append(item)

    return results
