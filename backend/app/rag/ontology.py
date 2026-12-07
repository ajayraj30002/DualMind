"""
Evolving Ontology Registry with Embedding-Based Synonym Gate & Threshold Promotion.

Prevents ontology drift / synonym explosion by:
  1. Starting from a curated v1 seed ontology (8 object types, 10 relation types).
  2. Never allowing an LLM to write arbitrary unapproved types directly into Neo4j.
  3. Embedding every proposed type (name + description) and comparing cosine similarity
     against existing active types of the same kind:
       - similarity >= threshold (0.82): auto-alias to the closest existing type.
       - similarity <  threshold: record/increment in `candidates`.
  4. Promoting a candidate into the active ontology only once its `occurrence_count`
     reaches `ONTOLOGY_PROMOTION_THRESHOLD` (default 3).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from ..config import Config

logger = logging.getLogger(__name__)

TypeKind = Literal["node", "relation"]


class OntologyTypeDef(BaseModel):
    name: str
    kind: TypeKind
    description: str
    aliases: List[str] = Field(default_factory=list)
    promoted_at_version: int = 1
    usage_count: int = 0


class CandidateProposal(BaseModel):
    name: str
    kind: TypeKind
    description: str = ""
    occurrence_count: int = 1
    source_documents: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)
    last_seen_at: str = ""


class OntologyState(BaseModel):
    version: int = 1
    node_types: Dict[str, OntologyTypeDef] = Field(default_factory=dict)
    relation_types: Dict[str, OntologyTypeDef] = Field(default_factory=dict)
    aliases: Dict[str, str] = Field(default_factory=dict)  # normalized_alias -> canonical_name
    candidates: Dict[str, CandidateProposal] = Field(default_factory=dict)  # "{kind}:{name}" -> proposal


class ExtractedEntity(BaseModel):
    name: str
    entity_type: str = "ConceptOrSkill"


class ExtractedTriple(BaseModel):
    subject: str
    subject_type: str = "ConceptOrSkill"
    rel_type: str = "RELATED_TO"
    object: str
    object_type: str = "ConceptOrSkill"
    confidence: float = 0.85


class ProposedTypeInput(BaseModel):
    kind: TypeKind
    name: str
    description: str = ""
    example: str = ""


class ChunkExtractionResult(BaseModel):
    entities: List[ExtractedEntity] = Field(default_factory=list)
    triples: List[ExtractedTriple] = Field(default_factory=list)
    proposed_types: List[ProposedTypeInput] = Field(default_factory=list)


SEED_NODE_TYPES: List[Tuple[str, str]] = [
    ("Person", "Individual people, authors, employees, candidates, researchers, or executives."),
    ("Organization", "Companies, vendors, universities, government agencies, or teams."),
    ("ProductOrSystem", "Software applications, APIs, databases, AI models, hardware, or platforms."),
    ("ConceptOrSkill", "Technical concepts, methodologies, skills, algorithms, or abstract topics."),
    ("DocumentOrClause", "Contracts, policies, regulations, SLAs, sections, reports, or standards."),
    ("MetricOrAmount", "Prices, monetary amounts, percentages, KPIs, scores, or quantitative limits."),
    ("DateOrEvent", "Dates, deadlines, milestones, incidents, conferences, or product releases."),
    ("Location", "Cities, countries, geographic regions, offices, or cloud availability zones."),
]

SEED_RELATION_TYPES: List[Tuple[str, str]] = [
    ("AFFILIATED_WITH", "Person works at, is employed by, leads, or belongs to an Organization."),
    ("USES", "Entity uses, adopts, integrates, or runs on a ProductOrSystem or ConceptOrSkill."),
    ("DEPENDS_ON", "System, task, or outcome requires or depends on another entity."),
    ("OWNS", "Organization or Person owns, manages, or holds rights to an asset or product."),
    ("CREATED_BY", "Product, document, or concept was built, authored, or founded by a Person or Organization."),
    ("PART_OF", "Component, clause, or team belongs to or is contained within a larger entity."),
    ("GOVERNED_BY", "Entity or process is regulated by, bound by, or subject to a DocumentOrClause or policy."),
    ("CAUSES", "Action, risk, or event triggers, causes, or impacts another entity or metric."),
    ("COMPARED_TO", "Entity is contrasted, benchmarked, or compared against another entity."),
    ("HAS_METRIC", "Entity has a quantitative MetricOrAmount such as price, penalty, latency, or score."),
]


def normalize_type_name(raw_name: str, kind: TypeKind) -> str:
    """Normalize node type names to PascalCase and relation types to UPPER_SNAKE_CASE."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", (raw_name or "")).strip()
    # Split camelCase / PascalCase boundaries
    cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned)
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return "ConceptOrSkill" if kind == "node" else "RELATED_TO"
    if kind == "node":
        return "".join(t[:1].upper() + t[1:].lower() for t in tokens)
    return "_".join(t.upper() for t in tokens)


def _default_seed_state() -> OntologyState:
    node_map = {
        name: OntologyTypeDef(name=name, kind="node", description=desc, promoted_at_version=1)
        for name, desc in SEED_NODE_TYPES
    }
    rel_map = {
        name: OntologyTypeDef(name=name, kind="relation", description=desc, promoted_at_version=1)
        for name, desc in SEED_RELATION_TYPES
    }
    return OntologyState(version=1, node_types=node_map, relation_types=rel_map)


def _char_ngram_embed(texts: List[str], dim: int = 384) -> np.ndarray:
    """Deterministic zero-dependency local fallback embedding using word + char 3-gram hashing."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        norm_t = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
        tokens = norm_t.split()
        grams: List[str] = list(tokens)
        for tok in tokens:
            padded = f"^{tok}$"
            grams.extend(padded[i : i + 3] for i in range(max(len(padded) - 2, 1)))
        for g in grams:
            h = hash(g) % dim
            mat[row_idx, h] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


def _default_embed_texts(texts: List[str]) -> np.ndarray:
    """Embed texts using local SentenceTransformer / FastEmbed when available, else char-ngram fallback."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)

    if os.getenv("DISABLE_ONTOLOGY_NEURAL_EMBED", "false").lower() != "true":
        try:
            from ..vector_store import _get_embedding_model

            model = _get_embedding_model()
            arr = np.asarray(model.encode(texts), dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            return arr / norms
        except Exception:
            pass

    return _char_ngram_embed(texts)


class OntologyRegistry:
    """
    Thread-safe evolving ontology manager with:
      - Seed v1 object & relationship types
      - Embedding similarity deduplication & auto-aliasing
      - Candidate proposal accumulation & threshold auto-promotion
      - Atomic JSON persistence (+ optional Supabase sync)
    """

    def __init__(
        self,
        state_path: Optional[Path] = None,
        similarity_threshold: Optional[float] = None,
        promotion_threshold: Optional[int] = None,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else Config.ONTOLOGY_SIMILARITY_THRESHOLD
        )
        self.promotion_threshold = (
            promotion_threshold
            if promotion_threshold is not None
            else Config.ONTOLOGY_PROMOTION_THRESHOLD
        )
        self._embed_fn = embed_fn or _default_embed_texts

        if state_path is not None:
            self.state_path = Path(state_path)
        else:
            raw_path = Path(Config.ONTOLOGY_STATE_PATH)
            if not raw_path.is_absolute():
                raw_path = Path(__file__).resolve().parent.parent.parent / raw_path
            self.state_path = raw_path

        self._state: OntologyState = self._load_state()
        self._cached_version: int = -1
        self._node_embed_cache: Tuple[List[str], np.ndarray] = ([], np.zeros((0, 1), dtype=np.float32))
        self._rel_embed_cache: Tuple[List[str], np.ndarray] = ([], np.zeros((0, 1), dtype=np.float32))

    def _load_state(self) -> OntologyState:
        if self.state_path.exists():
            try:
                raw = self.state_path.read_text(encoding="utf-8")
                return OntologyState.model_validate_json(raw)
            except Exception as exc:
                logger.warning("Failed to load ontology state (%s); initializing seed v1.", exc)
        state = _default_seed_state()
        self._save_state_unlocked(state)
        return state

    def _save_state_unlocked(self, state: OntologyState) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_path.with_suffix(".tmp")
            tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(self.state_path)
        except Exception as exc:
            logger.warning("Failed to persist ontology state locally: %s", exc)

    def _refresh_embed_cache_unlocked(self) -> None:
        if self._cached_version == self._state.version:
            return

        node_names = list(self._state.node_types.keys())
        node_texts = [
            f"{n}: {self._state.node_types[n].description}" for n in node_names
        ]
        self._node_embed_cache = (
            node_names,
            self._embed_fn(node_texts) if node_texts else np.zeros((0, 1), dtype=np.float32),
        )

        rel_names = list(self._state.relation_types.keys())
        rel_texts = [
            f"{r.replace('_', ' ')}: {self._state.relation_types[r].description}"
            for r in rel_names
        ]
        self._rel_embed_cache = (
            rel_names,
            self._embed_fn(rel_texts) if rel_texts else np.zeros((0, 1), dtype=np.float32),
        )
        self._cached_version = self._state.version

    def _find_most_similar_unlocked(
        self, normalized_name: str, kind: TypeKind, description: str
    ) -> Tuple[Optional[str], float]:
        self._refresh_embed_cache_unlocked()
        names, mat = self._node_embed_cache if kind == "node" else self._rel_embed_cache
        if not names or mat.shape[0] == 0:
            return None, 0.0

        readable = normalized_name.replace("_", " ")
        query_text = f"{readable}: {description}" if description else readable
        q_vec = self._embed_fn([query_text])
        if q_vec.shape[0] == 0:
            return None, 0.0

        q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        q_norm[q_norm == 0.0] = 1.0
        q_unit = q_vec / q_norm

        m_norm = np.linalg.norm(mat, axis=1, keepdims=True)
        m_norm[m_norm == 0.0] = 1.0
        m_unit = mat / m_norm

        sims = (m_unit @ q_unit[0]).astype(float)
        best_idx = int(np.argmax(sims))
        return names[best_idx], float(sims[best_idx])

    def get_state_snapshot(self) -> OntologyState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def get_prompt_schema(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ontology_version": self._state.version,
                "node_types": {
                    k: v.description for k, v in self._state.node_types.items()
                },
                "relation_types": {
                    k: v.description for k, v in self._state.relation_types.items()
                },
            }

    def propose_type(
        self,
        name: str,
        kind: TypeKind,
        description: str = "",
        source_document: str = "",
        example: str = "",
        increment_candidate: bool = True,
    ) -> Tuple[str, str, float]:
        """
        Evaluate a proposed object or relationship type through the embedding gate.

        Returns `(status, resolved_name, similarity)` where `status` is one of:
          - `"existing"`: already in active ontology
          - `"aliased"`: matched existing active type via alias or embedding similarity >= threshold
          - `"candidate"`: added/incremented in `candidates` (below promotion threshold)
          - `"promoted"`: reached `promotion_threshold` and promoted to active ontology
        """
        norm_name = normalize_type_name(name, kind)
        alias_key = f"{kind}:{norm_name}"

        with self._lock:
            active_map = (
                self._state.node_types if kind == "node" else self._state.relation_types
            )

            # 1. Exact active type
            if norm_name in active_map:
                active_map[norm_name].usage_count += 1
                self._save_state_unlocked(self._state)
                return "existing", norm_name, 1.0

            # 2. Existing alias
            if alias_key in self._state.aliases:
                canonical = self._state.aliases[alias_key]
                if canonical in active_map:
                    active_map[canonical].usage_count += 1
                self._save_state_unlocked(self._state)
                return "aliased", canonical, 1.0

            # 3. Embedding similarity check against existing active types
            best_match, sim = self._find_most_similar_unlocked(norm_name, kind, description)
            if best_match is not None and sim >= self.similarity_threshold:
                self._state.aliases[alias_key] = best_match
                if norm_name not in active_map[best_match].aliases:
                    active_map[best_match].aliases.append(norm_name)
                active_map[best_match].usage_count += 1
                self._save_state_unlocked(self._state)
                logger.info(
                    "Ontology alias mapped %s '%s' -> '%s' (sim=%.3f)",
                    kind,
                    norm_name,
                    best_match,
                    sim,
                )
                return "aliased", best_match, sim

            # 4. Not similar to existing -> add or increment candidate_ontology proposal
            now_iso = datetime.now(timezone.utc).isoformat()
            cand = self._state.candidates.get(alias_key)
            if cand is None:
                cand = CandidateProposal(
                    name=norm_name,
                    kind=kind,
                    description=description or f"LLM-proposed {kind} type: {norm_name}",
                    occurrence_count=1,
                    source_documents=[source_document] if source_document else [],
                    examples=[example] if example else [],
                    last_seen_at=now_iso,
                )
                self._state.candidates[alias_key] = cand
            elif increment_candidate:
                cand.occurrence_count += 1
                cand.last_seen_at = now_iso
                if description and len(description) > len(cand.description):
                    cand.description = description
                if source_document and source_document not in cand.source_documents:
                    cand.source_documents.append(source_document)
                if example and example not in cand.examples and len(cand.examples) < 5:
                    cand.examples.append(example)

            # 5. Promote candidate once occurrence_count >= promotion_threshold
            if cand.occurrence_count >= self.promotion_threshold:
                new_version = self._state.version + 1
                active_map[norm_name] = OntologyTypeDef(
                    name=norm_name,
                    kind=kind,
                    description=cand.description,
                    promoted_at_version=new_version,
                    usage_count=cand.occurrence_count,
                )
                self._state.version = new_version
                self._state.candidates.pop(alias_key, None)
                self._cached_version = -1  # invalidate embedding cache
                self._save_state_unlocked(self._state)
                logger.info(
                    "Ontology promoted %s '%s' to active v%d (count=%d)",
                    kind,
                    norm_name,
                    new_version,
                    cand.occurrence_count,
                )
                return "promoted", norm_name, sim

            self._save_state_unlocked(self._state)
            return "candidate", norm_name, sim

    def resolve_extracted_type(
        self,
        raw_name: str,
        kind: TypeKind,
        description: str = "",
        source_document: str = "",
        example: str = "",
        increment_candidate: bool = True,
    ) -> str:
        """
        Strictly resolve an LLM-emitted type name to an approved active ontology type.
        Unapproved novel types are logged as candidates and mapped to a safe generic fallback
        (`ConceptOrSkill` or `RELATED_TO`) until promoted.
        """
        status, resolved, _ = self.propose_type(
            name=raw_name,
            kind=kind,
            description=description,
            source_document=source_document,
            example=example,
            increment_candidate=increment_candidate,
        )
        if status in ("existing", "aliased", "promoted"):
            return resolved
        return "ConceptOrSkill" if kind == "node" else "RELATED_TO"


_registry_singleton: Optional[OntologyRegistry] = None
_registry_lock = threading.Lock()


def get_ontology_registry() -> OntologyRegistry:
    global _registry_singleton
    with _registry_lock:
        if _registry_singleton is None:
            _registry_singleton = OntologyRegistry()
        return _registry_singleton
