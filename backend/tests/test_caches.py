"""Unit and integration tests for DualMind's SHA-256 Direct, Semantic, Retrieval, and Embedding Caches."""
from __future__ import annotations

import asyncio
import os
import sys
import types
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DISABLE_SEMANTIC_ROUTER", "true")
os.environ.setdefault("DISABLE_NEURAL_MEMORY_EMBED", "true")
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")

if "app.rag.closed_domain" not in sys.modules:
    _cd = types.ModuleType("app.rag.closed_domain")
    _cd.search_closed_domain = lambda q, uid, top_k=5, filename=None: []
    _cd.supabase = None
    sys.modules["app.rag.closed_domain"] = _cd

if "app.rag.open_domain" not in sys.modules:
    _od = types.ModuleType("app.rag.open_domain")
    _od.search_open_domain = lambda q, top_k=3: []
    sys.modules["app.rag.open_domain"] = _od

from app.cache import (
    DualMindCacheManager,
    EmbeddingCache,
    RetrievalCache,
    SemanticCache,
    get_cache_manager,
    sha256_hex,
)
from app.memory.embeddings import embed_memory_text
from app.rag import hybrid


def test_sha256_keys_are_deterministic_and_collision_safe():
    k1 = sha256_hex("u1|closed", "file.pdf")
    k2 = sha256_hex("u1", "closed|file.pdf")
    assert len(k1) == 64
    assert len(k2) == 64
    assert k1 != k2


def test_embedding_cache_single_and_batch_sha256():
    cache = EmbeddingCache(max_size=16, ttl_seconds=60)
    calls = {"single": 0, "batch": 0}

    def single_fn(txt: str):
        calls["single"] += 1
        return [1.0, 0.0, 0.0]

    v1 = cache.get_or_compute("  Quarterly   Report\n", "mini-lm", 3, single_fn)
    v2 = cache.get_or_compute("Quarterly Report", "mini-lm", 3, single_fn)
    assert calls["single"] == 1
    assert v1 == v2 == [1.0, 0.0, 0.0]

    # Mutating returned vector does not mutate cached copy
    v1[0] = 999.0
    assert cache.get("Quarterly Report", "mini-lm", 3) == [1.0, 0.0, 0.0]

    def batch_fn(missing):
        calls["batch"] += 1
        return [[float(len(t)), 1.0, 0.0] for t in missing]

    vecs = cache.get_many_or_compute(
        ["Quarterly Report", "Brand new chunk", "Brand new chunk"],
        "mini-lm",
        3,
        batch_fn,
    )
    assert calls["batch"] == 1
    assert len(vecs) == 3
    assert vecs[0] == [1.0, 0.0, 0.0]
    assert vecs[1] == vecs[2]

    # Memory embedding helper also caches via global manager
    get_cache_manager().clear_all()
    m1 = embed_memory_text("User relocated to Lisbon")
    m2 = embed_memory_text("User relocated to Lisbon")
    assert m1 == m2
    assert get_cache_manager().embedding_cache.stats()["hits"] >= 1


def test_direct_cache_sha256_hit_and_isolation(monkeypatch):
    llm_calls = {"n": 0}

    async def fake_stream(system_prompt, user_prompt, temperature=0.2, max_tokens=1500, model=None):
        llm_calls["n"] += 1
        yield f"Answer #{llm_calls['n']}"

    monkeypatch.setattr(hybrid, "_stream_unified_llm", fake_stream)
    hybrid._query_cache.clear()

    r1 = asyncio.run(hybrid.hybrid_search(question="/direct What is SHA-256?", user_id="u1"))
    r2 = asyncio.run(hybrid.hybrid_search(question="/direct   what is sha-256? ", user_id="u1"))
    # Different user must miss
    r3 = asyncio.run(hybrid.hybrid_search(question="/direct what is sha-256?", user_id="u2"))

    assert llm_calls["n"] == 2
    assert r1["answer"] == "Answer #1"
    assert r2["answer"] == "Answer #1"
    assert r2["routing_metadata"]["cache_hit"] == "direct"
    assert len(r2["routing_metadata"]["cache_key"]) == 64
    assert r3["answer"] == "Answer #2"


def test_semantic_cache_hits_paraphrase_and_blocks_numeric_and_user_mismatch(monkeypatch):
    # Deterministic controlled embeddings for paraphrase pair vs unrelated/number mismatch
    vec_map = {
        "what is the refund policy for annual subscriptions?": [1.0, 0.0, 0.0],
        "explain refund policy for annual subscriptions please": [0.99, 0.14, 0.0],
        "what is the refund policy for 2024 subscriptions?": [1.0, 0.0, 0.0],
        "what is the refund policy for 2025 subscriptions?": [1.0, 0.0, 0.0],
    }

    mgr = get_cache_manager()
    hybrid._query_cache.clear()
    monkeypatch.setattr(
        mgr,
        "embed_for_cache",
        lambda txt: vec_map.get(" ".join(txt.lower().split()), [0.0, 0.0, 1.0]),
    )

    llm_calls = {"n": 0}

    async def fake_stream(system_prompt, user_prompt, temperature=0.2, max_tokens=1500, model=None):
        llm_calls["n"] += 1
        yield f"Policy answer #{llm_calls['n']}"

    def fake_closed(question, user_id, top_k=5, filename=None):
        return [
            {
                "content": "Annual subscriptions are refundable within 14 days.",
                "filename": "policy.pdf",
                "score": 0.92,
                "source_type": "closed",
            }
        ]

    monkeypatch.setattr(hybrid, "_stream_unified_llm", fake_stream)
    monkeypatch.setattr(hybrid, "search_closed_domain", fake_closed)

    r1 = asyncio.run(
        hybrid.hybrid_search(
            question="What is the refund policy for annual subscriptions?",
            user_id="u1",
            filename="policy.pdf",
            search_type="closed",
        )
    )
    # Near-paraphrase misses DirectCache but hits SemanticCache
    r2 = asyncio.run(
        hybrid.hybrid_search(
            question="Explain refund policy for annual subscriptions please",
            user_id="u1",
            filename="policy.pdf",
            search_type="closed",
        )
    )
    assert llm_calls["n"] == 1
    assert r2["answer"] == r1["answer"]
    assert r2["routing_metadata"]["cache_hit"] == "semantic"
    assert r2["routing_metadata"]["semantic_cache_similarity"] >= 0.90

    # Cross-user must NEVER hit u1's semantic cache
    r_other_user = asyncio.run(
        hybrid.hybrid_search(
            question="Explain refund policy for annual subscriptions please",
            user_id="u2",
            filename="policy.pdf",
            search_type="closed",
        )
    )
    assert llm_calls["n"] == 2
    assert r_other_user["routing_metadata"].get("cache_hit") is None

    # Numeric guard: 2024 cached query must NOT match 2025 query even with 1.0 embedding cosine!
    asyncio.run(
        hybrid.hybrid_search(
            question="What is the refund policy for 2024 subscriptions?",
            user_id="u1",
            filename="policy.pdf",
            search_type="closed",
        )
    )
    r_2025 = asyncio.run(
        hybrid.hybrid_search(
            question="What is the refund policy for 2025 subscriptions?",
            user_id="u1",
            filename="policy.pdf",
            search_type="closed",
        )
    )
    assert llm_calls["n"] == 4
    assert r_2025["routing_metadata"].get("cache_hit") is None

    # Deictic guard with active conversation context
    assert SemanticCache.is_eligible(
        question="Summarize it for me please",
        incognito=False,
        conversation_context="Prior discussion about Q4 earnings",
    ) is False


def test_retrieval_cache_reuse_across_models_deepcopy_and_user_invalidation(monkeypatch):
    graph_calls = {"n": 0}
    llm_calls = {"n": 0}

    def fake_graph(question, user_id, top_k=8, filename=None):
        graph_calls["n"] += 1
        return [
            {
                "content": "Vendor A costs $10/seat; Vendor B costs $14/seat.",
                "filename": "vendors.pdf",
                "score": 0.95,
                "source_type": "PDF Document",
            }
        ]

    async def fake_stream(system_prompt, user_prompt, temperature=0.2, max_tokens=1500, model=None):
        llm_calls["n"] += 1
        yield f"Model={model} answer #{llm_calls['n']}"

    monkeypatch.setattr(hybrid, "search_graph_rag", fake_graph)
    monkeypatch.setattr(hybrid, "_stream_unified_llm", fake_stream)
    hybrid._query_cache.clear()

    # 1) Initial GraphRAG call runs retriever + LLM
    r1 = asyncio.run(
        hybrid.hybrid_search(
            question="/graph compare Vendor A and Vendor B pricing",
            user_id="u1",
            filename="vendors.pdf",
            search_type="closed",
        )
    )
    assert graph_calls["n"] == 1
    assert llm_calls["n"] == 1

    # 2) Same question with different conversation_context misses Direct+Semantic response caches,
    #    but REUSES RetrievalCache so GraphRAG/Neo4j is NOT called a second time!
    r2 = asyncio.run(
        hybrid.hybrid_search(
            question="/graph compare Vendor A and Vendor B pricing",
            user_id="u1",
            filename="vendors.pdf",
            search_type="closed",
            conversation_context="Format the comparison as a markdown table",
        )
    )
    assert graph_calls["n"] == 1
    assert llm_calls["n"] == 2
    assert "graph_rag" in r2["routing_metadata"].get("retrieval_cache_hits", [])

    # 3) Invalidating u1's caches (e.g. after PDF upload/delete) forces fresh retrieval
    get_cache_manager().invalidate_user("u1")
    r3 = asyncio.run(
        hybrid.hybrid_search(
            question="/graph compare Vendor A and Vendor B pricing",
            user_id="u1",
            filename="vendors.pdf",
            search_type="closed",
            conversation_context="Format the comparison as a markdown table",
        )
    )
    assert graph_calls["n"] == 2
    assert llm_calls["n"] == 3
    assert r3["answer"].endswith("answer #3")


def test_retrieval_cache_deepcopy_and_manager_isolation():
    mgr = DualMindCacheManager()
    k = RetrievalCache.build_key(retriever="closed_rag", query="Q1", user_id="u1", filename="doc.pdf")
    mgr.retrieval_cache.set(k, [{"content": "hello", "score": 0.9}], user_id="u1")

    first = mgr.retrieval_cache.get(k)
    first[0]["content"] = "MUTATED"
    second = mgr.retrieval_cache.get(k)
    assert second[0]["content"] == "hello"

    # Invalidating u1 preserves u2 entries
    mgr.direct_cache.set("d_u1", {"answer": "a"}, user_id="u1")
    mgr.direct_cache.set("d_u2", {"answer": "b"}, user_id="u2")
    stats = mgr.invalidate_user("u1")
    assert stats["direct_removed"] == 1
    assert mgr.direct_cache.get("d_u1") is None
    assert mgr.direct_cache.get("d_u2") == {"answer": "b"}
