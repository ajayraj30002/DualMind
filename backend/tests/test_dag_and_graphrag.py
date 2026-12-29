"""Unit tests for Parallel DAG Executor and LazyGraphRAG multi-hop retrieval."""
from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")

from app.rag.dag_executor import execute_dag_retrieval
from app.rag.graph_rag import extract_salient_entities, search_graph_rag
from app.routing.taxonomy import DAGStep, ExecutionDAG, IntentClass, RetrievalScope


def test_dag_executor_runs_independent_steps_concurrently():
    call_log = []

    def fake_local(query, user_id, top_k=8, filename=None):
        time.sleep(0.12)
        call_log.append(("local", query))
        return [{"content": "Q3 refund window is 30 days.", "filename": "policy.pdf", "score": 0.9}]

    def fake_graph(query, user_id, top_k=8, filename=None):
        call_log.append(("graph", query))
        return []

    def fake_web(query, top_k=4):
        time.sleep(0.12)
        call_log.append(("web", query))
        return [{"content": "Stripe standard pricing is 2.9% + 30c.", "title": "Stripe", "url": "https://stripe.com"}]

    dag = ExecutionDAG(
        resolved_query="Compare Q3 refund policy with Stripe pricing",
        steps=[
            DAGStep(id="s1", intent=IntentClass.LOCAL_RAG, retrieval_scope=RetrievalScope.LOCAL_FACT_RAG, query="refund policy", depends_on=[]),
            DAGStep(id="s2", intent=IntentClass.WEB_SEARCH, retrieval_scope=RetrievalScope.LIVE_WEB, query="Stripe pricing", depends_on=[]),
            DAGStep(id="s3", intent=IntentClass.DEEP_RESEARCH, retrieval_scope=RetrievalScope.NONE, query="synthesize", depends_on=["s1", "s2"]),
        ],
    )

    t0 = time.perf_counter()
    res = asyncio.run(
        execute_dag_retrieval(
            dag=dag,
            user_id="u1",
            filename="policy.pdf",
            search_type="hybrid",
            local_search_fn=fake_local,
            graph_search_fn=fake_graph,
            web_search_fn=fake_web,
        )
    )
    elapsed = time.perf_counter() - t0

    # Because s1 and s2 sleep 0.12s each in parallel threads, total time should be < 0.22s
    assert elapsed < 0.22
    assert len(res.closed_results) == 1
    assert len(res.open_results) == 1
    assert res.executed_steps == ["s1", "s2", "s3"]


def test_lazy_graph_rag_2hop_entity_bridging(monkeypatch):
    # Chunk 0 matches query ("Acme Corp"), shares entity "Project Helios" with Chunk 2 (which mentions "SLA penalty")
    corpus = [
        {"content": "Acme Corp signed the master services agreement for Project Helios in January.", "filename": "msa.pdf", "chunk_index": 0, "score": 0.85, "source_type": "PDF Document"},
        {"content": "General office parking guidelines and visitor badge rules.", "filename": "msa.pdf", "chunk_index": 1, "score": 0.10, "source_type": "PDF Document"},
        {"content": "Under Project Helios, any downtime exceeding 4 hours triggers a 15% SLA penalty.", "filename": "msa.pdf", "chunk_index": 2, "score": 0.20, "source_type": "PDF Document"},
    ]

    monkeypatch.setattr(
        "app.rag.graph_rag._fetch_all_chunks_for_graph",
        lambda uid, filename=None, max_chunks=120: corpus,
    )

    ents = extract_salient_entities(corpus[0]["content"])
    assert "project helios" in ents
    assert "acme corp" in ents

    results = search_graph_rag(
        "What penalties apply to Acme Corp?",
        user_id="u1",
        top_k=3,
        filename="msa.pdf",
        seed_search_fn=lambda q, uid, top_k=5, filename=None: [corpus[0]],
    )
    contents = [r["content"] for r in results]
    assert corpus[0]["content"] in contents
    assert corpus[2]["content"] in contents
    assert all(r["retrieval_type"] == "graph_rag" for r in results)


def test_neo4j_ingest_query_delete_and_fallback(monkeypatch):
    from app.rag import neo4j_graph

    recorded_runs = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def run(self, query, **params):
            recorded_runs.append((query, params))
            if "RETURN c.chunk_key AS chunk_key" in query:
                return [
                    {
                        "chunk_key": "u1::msa.pdf::0",
                        "filename": "msa.pdf",
                        "chunk_index": 0,
                        "content": "Acme Corp signed Project Helios in January.",
                        "min_hop": 0,
                        "path_hits": 2,
                        "entities": ["acme corp", "project helios"],
                    },
                    {
                        "chunk_key": "u1::msa.pdf::2",
                        "filename": "msa.pdf",
                        "chunk_index": 2,
                        "content": "Project Helios triggers a 15% SLA penalty.",
                        "min_hop": 1,
                        "path_hits": 1,
                        "entities": ["project helios"],
                    },
                ]
            return []

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    driver = FakeDriver()
    count = neo4j_graph.ingest_document_graph(
        user_id="u1",
        filename="msa.pdf",
        chunks=[
            "Acme Corp signed Project Helios in January.",
            "Parking guidelines.",
            "Project Helios triggers a 15% SLA penalty.",
        ],
        driver=driver,
    )
    assert count == 3
    assert any("MERGE (c:Chunk" in q for q, _ in recorded_runs)
    assert any("NEXT_CHUNK" in q for q, _ in recorded_runs)

    # Query via Neo4j path
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://demo.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_PASSWORD", "secret")
    monkeypatch.setattr("app.rag.neo4j_graph.get_neo4j_driver", lambda: driver)

    res = search_graph_rag(
        "What SLA penalty applies to Acme Corp?",
        user_id="u1",
        top_k=4,
        filename="msa.pdf",
        seed_search_fn=lambda q, uid, top_k=5, filename=None: [
            {"content": "Acme Corp signed Project Helios in January.", "filename": "msa.pdf", "chunk_index": 0, "score": 0.9}
        ],
    )
    assert len(res) == 2
    assert res[0]["retrieval_type"] == "neo4j_graph_rag"
    assert any("15% SLA penalty" in r["content"] for r in res)

    # Delete graph document + orphan pruning
    assert neo4j_graph.delete_document_graph("u1", "msa.pdf", driver=driver) is True
    assert any("DETACH DELETE c, d" in q for q, _ in recorded_runs)
    assert any("DETACH DELETE e" in q for q, _ in recorded_runs)

    # Fallback when Neo4j raises (e.g., AuraDB Free paused after 72h)
    class FailingDriver:
        def session(self, database=None):
            raise RuntimeError("ServiceUnavailable: AuraDB paused")

    monkeypatch.setattr("app.rag.neo4j_graph.get_neo4j_driver", lambda: FailingDriver())
    monkeypatch.setattr(
        "app.rag.graph_rag._fetch_all_chunks_for_graph",
        lambda uid, filename=None, max_chunks=120: [
            {"content": "Acme Corp signed Project Helios.", "filename": "msa.pdf", "chunk_index": 0, "score": 0.85, "source_type": "PDF Document"},
            {"content": "Project Helios SLA penalty is 15%.", "filename": "msa.pdf", "chunk_index": 2, "score": 0.2, "source_type": "PDF Document"},
        ],
    )
    fallback_res = search_graph_rag(
        "Acme Corp penalty?",
        user_id="u1",
        top_k=3,
        filename="msa.pdf",
        seed_search_fn=lambda q, uid, top_k=5, filename=None: [
            {"content": "Acme Corp signed Project Helios.", "filename": "msa.pdf", "chunk_index": 0, "score": 0.85, "source_type": "PDF Document"}
        ],
    )
    assert any(r["retrieval_type"] == "graph_rag" for r in fallback_res)


def test_deep_research_scales_web_and_doc_caps():
    from app.rag.prompts import build_rag_prompts

    seen_calls = []

    def fake_graph(query, user_id, top_k=8, filename=None):
        seen_calls.append(("closed", top_k))
        return [{"content": f"Doc chunk {i}", "filename": filename or "a.pdf", "score": 0.9 - i * 0.01} for i in range(top_k)]

    def fake_web(query, top_k=5):
        seen_calls.append(("web", top_k))
        return [{"title": f"Web {i}", "url": f"https://example.com/{i}", "content": f"Snippet {i}", "score": 0.9} for i in range(top_k)]

    dag = ExecutionDAG(
        resolved_query="Deep research comparison",
        steps=[
            DAGStep(
                id="s1",
                intent=IntentClass.DEEP_RESEARCH,
                retrieval_scope=RetrievalScope.HYBRID_RAG_WEB,
                query="Deep research comparison",
                depends_on=[],
            )
        ],
    )
    res = asyncio.run(
        execute_dag_retrieval(
            dag=dag,
            user_id="u1",
            filename="report.pdf",
            search_type="hybrid",
            local_search_fn=fake_graph,
            graph_search_fn=fake_graph,
            web_search_fn=fake_web,
            deep_research=True,
        )
    )
    assert ("closed", 12) in seen_calls
    assert ("web", 8) in seen_calls
    assert len(res.open_results) == 8
    assert len(res.closed_results) == 12

    web_srcs = [{"source_type": "Web Search", "title": f"Web {i}", "url": f"https://example.com/{i}", "content": f"Web body {i}"} for i in range(1, 9)]
    pdf_srcs = [{"source_type": "PDF Document", "filename": "report.pdf", "content": f"Doc paragraph {i}"} for i in range(1, 13)]
    _, rag_prompt, _, _ = build_rag_prompts("Deep research comparison", pdf_srcs + web_srcs, intent="DEEP_RESEARCH")
    assert "Doc paragraph 12" in rag_prompt
    assert "Web body 7" in rag_prompt
    assert "Web body 8" not in rag_prompt

