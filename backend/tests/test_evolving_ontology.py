"""Unit tests for Evolving Ontology Registry, Embedding Gate, and Background Enrichment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.ontology import OntologyRegistry
from app.rag.ontology_extractor import enrich_document_ontology_graph, extract_chunk_knowledge


def _fake_embed_fn(texts: List[str]) -> np.ndarray:
    """
    Deterministic test embedder mapping:
      - 'AFFILIATED_WITH' & 'EMPLOYED_BY' -> very close vectors (cosine > 0.96)
      - 'Organization' & 'VendorCompany' -> very close vectors (cosine > 0.96)
      - 'ClinicalTrial' / 'REGULATED_BY_FDA' -> orthogonal novel vectors (cosine < 0.2)
    """
    vecs = []
    for t in texts:
        low = t.lower()
        v = np.zeros(8, dtype=np.float32)
        if "affiliated" in low or "employed by" in low or "works at" in low:
            v[0] = 1.0
            v[1] = 0.1 if "employed" in low else 0.0
        elif "organization" in low or "vendor" in low or "company" in low:
            v[2] = 1.0
            v[3] = 0.1 if "vendor" in low else 0.0
        elif "clinical" in low or "trial" in low:
            v[4] = 1.0
        elif "fda" in low or "approved by" in low:
            v[5] = 1.0
        else:
            # Spread remaining seed types cleanly across hash buckets
            idx = (abs(hash(low)) % 2) + 6
            v[idx] = 1.0
        n = np.linalg.norm(v)
        vecs.append(v / (n if n > 0 else 1.0))
    return np.vstack(vecs)


def test_ontology_seed_and_embedding_alias_gate(tmp_path):
    state_file = tmp_path / "ontology.json"
    reg = OntologyRegistry(
        state_path=state_file,
        similarity_threshold=0.82,
        promotion_threshold=3,
        embed_fn=_fake_embed_fn,
    )
    snap = reg.get_state_snapshot()
    assert snap.version == 1
    assert len(snap.node_types) == 8
    assert len(snap.relation_types) == 10

    # Similar relation ("EMPLOYED_BY") -> auto-aliased to AFFILIATED_WITH, NOT added to candidates
    status, resolved, sim = reg.propose_type(
        name="EMPLOYED_BY",
        kind="relation",
        description="Person is employed by a company",
        source_document="resume.pdf",
    )
    assert status == "aliased"
    assert resolved == "AFFILIATED_WITH"
    assert sim >= 0.82
    assert "relation:EMPLOYED_BY" not in reg.get_state_snapshot().candidates

    # Similar node ("VendorCompany") -> auto-aliased to Organization
    status_n, resolved_n, _ = reg.propose_type(
        name="VendorCompany",
        kind="node",
        description="External vendor company",
        source_document="msa.pdf",
    )
    assert status_n == "aliased"
    assert resolved_n == "Organization"


def test_ontology_candidate_accumulation_and_promotion(tmp_path):
    state_file = tmp_path / "ontology.json"
    reg = OntologyRegistry(
        state_path=state_file,
        similarity_threshold=0.82,
        promotion_threshold=3,
        embed_fn=_fake_embed_fn,
    )

    # First & second appearances -> stays in candidates, resolves to safe fallback
    r1 = reg.resolve_extracted_type("ClinicalTrial", kind="node", description="Medical study", source_document="doc1.pdf")
    assert r1 == "ConceptOrSkill"
    snap1 = reg.get_state_snapshot()
    assert snap1.candidates["node:ClinicalTrial"].occurrence_count == 1
    assert "ClinicalTrial" not in snap1.node_types

    r2 = reg.resolve_extracted_type("ClinicalTrial", kind="node", description="Medical study", source_document="doc2.pdf")
    assert r2 == "ConceptOrSkill"
    assert reg.get_state_snapshot().candidates["node:ClinicalTrial"].occurrence_count == 2

    # Third appearance reaches promotion_threshold=3 -> promoted & version bumped!
    r3 = reg.resolve_extracted_type("ClinicalTrial", kind="node", description="Medical study", source_document="doc3.pdf")
    assert r3 == "ClinicalTrial"
    snap3 = reg.get_state_snapshot()
    assert snap3.version == 2
    assert "ClinicalTrial" in snap3.node_types
    assert "node:ClinicalTrial" not in snap3.candidates

    # Persistence check across reload
    reloaded = OntologyRegistry(
        state_path=state_file,
        similarity_threshold=0.82,
        promotion_threshold=3,
        embed_fn=_fake_embed_fn,
    )
    assert reloaded.get_state_snapshot().version == 2
    assert "ClinicalTrial" in reloaded.get_state_snapshot().node_types


def test_llm_triple_extraction_and_neo4j_enrichment_gated(tmp_path):
    state_file = tmp_path / "ontology.json"
    reg = OntologyRegistry(
        state_path=state_file,
        similarity_threshold=0.82,
        promotion_threshold=3,
        embed_fn=_fake_embed_fn,
    )

    def mock_llm(**kwargs) -> str:
        return json.dumps(
            {
                "entities": [
                    {"name": "alice smith", "entity_type": "Person"},
                    {"name": "phase 3 study", "entity_type": "ClinicalTrial"},
                ],
                "triples": [
                    {
                        "subject": "alice smith",
                        "subject_type": "Person",
                        "rel_type": "EMPLOYED_BY",
                        "object": "acme bio",
                        "object_type": "VendorCompany",
                        "confidence": 0.92,
                    },
                    {
                        "subject": "phase 3 study",
                        "subject_type": "ClinicalTrial",
                        "rel_type": "APPROVED_BY_FDA",
                        "object": "fda",
                        "object_type": "Organization",
                        "confidence": 0.88,
                    },
                ],
                "proposed_types": [
                    {"kind": "node", "name": "ClinicalTrial", "description": "Human medical trial"},
                    {"kind": "relation", "name": "APPROVED_BY_FDA", "description": "Drug cleared by FDA"},
                ],
            }
        )

    res = extract_chunk_knowledge(
        chunk_text="Alice Smith works at Acme Bio on the Phase 3 study approved by the FDA.",
        filename="bio.pdf",
        registry=reg,
        llm_caller=mock_llm,
    )

    # EMPLOYED_BY -> AFFILIATED_WITH, VendorCompany -> Organization
    assert res.triples[0].rel_type == "AFFILIATED_WITH"
    assert res.triples[0].object_type == "Organization"
    # Novel types (count < 3) are gated to fallback, NOT blindly written to Neo4j
    assert res.triples[1].subject_type == "ConceptOrSkill"
    assert res.triples[1].rel_type == "RELATED_TO"

    # Run background enrichment over 2 more chunks -> count reaches >= 3 -> promotes ClinicalTrial!
    neo4j_runs = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            neo4j_runs.append((query, params))
            return []

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    summary = enrich_document_ontology_graph(
        user_id="u1",
        filename="bio.pdf",
        chunks=[
            {"chunk_index": 0, "content": "Alice Smith works at Acme Bio on Phase 3 study."},
            {"chunk_index": 1, "content": "Phase 3 study was approved by FDA in Q2 2026."},
        ],
        registry=reg,
        driver=FakeDriver(),
        llm_caller=mock_llm,
    )
    assert summary["chunks_processed"] == 2
    assert summary["triples_ingested"] == 4
    assert "ClinicalTrial" in reg.get_state_snapshot().node_types
    assert any("MERGE (s)-[r:RELATED_TO" in q for q, _ in neo4j_runs)
