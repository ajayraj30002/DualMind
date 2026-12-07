"""
Ontology-Guided LLM Knowledge Graph Triple Extractor & Background Enricher.

Reads active object and relationship types from `OntologyRegistry`, prompts
`fast_workhorse` LLM to extract structured entities and triples, gates any novel
type proposals through embedding similarity + candidate accumulation, and stores
typed `Entity` / `RELATED_TO` edges in Neo4j AuraDB.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ..config import Config
from ..services.model_service import model_service
from .ontology import (
    ChunkExtractionResult,
    ExtractedEntity,
    ExtractedTriple,
    OntologyRegistry,
    get_ontology_registry,
    normalize_type_name,
)

logger = logging.getLogger(__name__)


def extract_chunk_knowledge(
    chunk_text: str,
    filename: str,
    registry: Optional[OntologyRegistry] = None,
    llm_caller: Optional[Callable[..., str]] = None,
) -> ChunkExtractionResult:
    """
    Extract typed entities, triples, and optional ontology proposals from one chunk.
    All types are strictly gated by `OntologyRegistry` (never blindly written).
    """
    if not chunk_text or len(chunk_text.strip()) < 30:
        return ChunkExtractionResult()

    reg = registry or get_ontology_registry()
    if llm_caller is None:
        try:
            from .hybrid import _call_unified_llm

            llm_caller = _call_unified_llm
        except Exception:
            return ChunkExtractionResult()

    schema = reg.get_prompt_schema()
    fast_model = model_service.resolve_tier_model("fast_workhorse")

    prompt = f"""Extract structured knowledge graph entities and relationships from the text below.

ACTIVE ONTOLOGY (v{schema['ontology_version']}):
Object (Node) Types:
{json.dumps(schema['node_types'], indent=2)}

Relationship Types:
{json.dumps(schema['relation_types'], indent=2)}

DOCUMENT: "{filename}"
TEXT:
\"\"\"
{chunk_text[:2500]}
\"\"\"

RULES:
1. Map entities and relationships to the ACTIVE ONTOLOGY types above whenever possible.
2. Only add an entry to `proposed_types` if an important domain concept genuinely does not fit any existing type.
3. Keep entity names concise and normalized (lowercase canonical form, e.g. "acme corp", "project helios").
4. Output ONLY valid JSON matching this schema:
{{
  "entities": [{{"name": "entity name", "entity_type": "ActiveNodeType"}}],
  "triples": [
    {{
      "subject": "entity a",
      "subject_type": "ActiveNodeType",
      "rel_type": "ACTIVE_REL_TYPE",
      "object": "entity b",
      "object_type": "ActiveNodeType",
      "confidence": 0.9
    }}
  ],
  "proposed_types": [
    {{"kind": "node|relation", "name": "CandidateName", "description": "concise definition", "example": "short example"}}
  ]
}}"""

    try:
        raw = llm_caller(
            system_prompt=(
                "You are a precision knowledge-graph extractor. Output ONLY valid JSON with "
                "no markdown fences or extra prose."
            ),
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=700,
            model=fast_model,
        )
        cleaned = raw.replace("```json", "").replace("```", "").strip()
        parsed = ChunkExtractionResult.model_validate(json.loads(cleaned))
    except Exception as exc:
        logger.debug("Ontology chunk extraction skipped (%s)", exc)
        return ChunkExtractionResult()

    # Count each novel type proposal at most once per chunk
    seen_proposals_in_chunk = set()

    def _dedup_resolve(raw_type: str, kind: str, example: str) -> str:
        norm = normalize_type_name(raw_type, kind)
        key = (kind, norm)
        should_inc = key not in seen_proposals_in_chunk
        seen_proposals_in_chunk.add(key)
        return reg.resolve_extracted_type(
            raw_type,
            kind=kind,
            source_document=filename,
            example=example,
            increment_candidate=should_inc,
        )

    # Evaluate explicit proposed_types first through embedding similarity + candidate count gate
    for prop in parsed.proposed_types[:6]:
        if prop.name.strip():
            norm = normalize_type_name(prop.name, prop.kind)
            key = (prop.kind, norm)
            should_inc = key not in seen_proposals_in_chunk
            seen_proposals_in_chunk.add(key)
            reg.propose_type(
                name=prop.name,
                kind=prop.kind,
                description=prop.description,
                source_document=filename,
                example=prop.example,
                increment_candidate=should_inc,
            )

    # Strictly normalize/gate every extracted entity & triple against the active ontology
    gated_entities: List[ExtractedEntity] = []
    seen_ent = set()
    for ent in parsed.entities[:20]:
        name_norm = (ent.name or "").strip().lower()
        if not name_norm or name_norm in seen_ent:
            continue
        seen_ent.add(name_norm)
        resolved_type = _dedup_resolve(ent.entity_type, "node", name_norm)
        gated_entities.append(ExtractedEntity(name=name_norm, entity_type=resolved_type))

    gated_triples: List[ExtractedTriple] = []
    for tr in parsed.triples[:20]:
        subj = (tr.subject or "").strip().lower()
        obj = (tr.object or "").strip().lower()
        if not subj or not obj or subj == obj:
            continue
        subj_type = _dedup_resolve(tr.subject_type, "node", subj)
        obj_type = _dedup_resolve(tr.object_type, "node", obj)
        rel_type = _dedup_resolve(tr.rel_type, "relation", f"{subj} -> {obj}")
        gated_triples.append(
            ExtractedTriple(
                subject=subj,
                subject_type=subj_type,
                rel_type=rel_type,
                object=obj,
                object_type=obj_type,
                confidence=max(0.0, min(1.0, float(tr.confidence))),
            )
        )

    return ChunkExtractionResult(
        entities=gated_entities,
        triples=gated_triples,
        proposed_types=parsed.proposed_types,
    )


def enrich_document_ontology_graph(
    user_id: str,
    filename: str,
    chunks: Sequence[Union[str, Dict[str, Any]]],
    registry: Optional[OntologyRegistry] = None,
    driver: Any = None,
    llm_caller: Optional[Callable[..., str]] = None,
    max_chunks: int = 30,
) -> Dict[str, Any]:
    """
    Background enrichment pipeline: extracts ontology-validated entities and typed
    triples across document chunks and writes them to Neo4j.
    """
    if not Config.ONTOLOGY_LLM_EXTRACTION:
        return {"chunks_processed": 0, "triples_ingested": 0, "skipped": "disabled"}

    from .neo4j_graph import ingest_typed_triples, is_neo4j_available

    if driver is None and not is_neo4j_available():
        return {"chunks_processed": 0, "triples_ingested": 0, "skipped": "neo4j_unconfigured"}

    reg = registry or get_ontology_registry()
    chunks_processed = 0
    triples_ingested = 0

    for idx, item in enumerate(list(chunks)[:max_chunks]):
        if isinstance(item, dict):
            chunk_index = int(item.get("chunk_index", idx))
            text = str(item.get("content") or item.get("chunk_text") or "")
        else:
            chunk_index = idx
            text = str(item or "")

        extraction = extract_chunk_knowledge(
            chunk_text=text,
            filename=filename,
            registry=reg,
            llm_caller=llm_caller,
        )
        chunks_processed += 1

        if extraction.entities or extraction.triples:
            ont_version = reg.get_state_snapshot().version
            added = ingest_typed_triples(
                user_id=user_id,
                filename=filename,
                chunk_index=chunk_index,
                entities=[e.model_dump() for e in extraction.entities],
                triples=[t.model_dump() for t in extraction.triples],
                ontology_version=ont_version,
                driver=driver,
            )
            triples_ingested += added

    return {
        "chunks_processed": chunks_processed,
        "triples_ingested": triples_ingested,
        "ontology_version": reg.get_state_snapshot().version,
    }
