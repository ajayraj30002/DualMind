"""Unit & integration tests for UI-triggered Ultra Deep Research & Exa REST client."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Config, sanitize_error_message
from app.rag import exa_domain, hybrid, ultra_deep_research


def test_exa_rest_search_normalizes_results_and_redacts_keys(monkeypatch):
    captured = {}

    class FakeResp:
        content = b"{}"

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {
                        "title": "FlashAttention-3 Paper",
                        "url": "https://arxiv.org/abs/2407.08608",
                        "publishedDate": "2024-07-11T00:00:00.000Z",
                        "text": "Asynchronous execution and FP8 low-precision GEMMs on H100 GPUs.",
                        "highlights": ["Achieves 75% utilization on H100 GPUs."],
                        "score": 0.89,
                    }
                ]
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr(Config, "EXA_API_KEY", "exa_test_secret_12345")
    monkeypatch.setattr(httpx, "post", fake_post)

    hits = exa_domain.search_exa_domain("FlashAttention-3 benchmarks", top_k=6, category="research paper")
    assert len(hits) == 1
    assert captured["url"] == "https://api.exa.ai/search"
    assert captured["headers"]["x-api-key"] == "exa_test_secret_12345"
    assert captured["json"]["numResults"] == 6
    assert captured["json"]["category"] == "research paper"
    assert hits[0]["provider"] == "exa"
    assert hits[0]["published_date"] == "2024-07-11"
    assert "H100 GPUs" in hits[0]["content"]

    redacted = sanitize_error_message("HTTP error with x-api-key=exa_test_secret_12345")
    assert "exa_test_secret_12345" not in redacted
    assert "[REDACTED]" in redacted


def test_ultra_deep_planner_limits_to_3_lanes_and_dedupes_domains():
    lanes = ultra_deep_research.plan_ultra_deep_queries(
        "Compare PostgreSQL 17 vs MySQL 8.4 scaling",
        has_exa=True,
        max_queries=5,  # must clamp to 3
        top_k_per_lane=6,
    )
    assert len(lanes) == 3
    providers = [ln.provider for ln in lanes]
    assert "tavily" in providers
    assert "exa" in providers
    assert all(ln.top_k == 6 for ln in lanes)

    raw_sources = [
        {"url": "https://vendor.example.com/a?utm_source=x", "title": "A1", "content": "Short", "score": 0.85, "provider": "tavily"},
        {"url": "https://vendor.example.com/a/", "title": "A1", "content": "Much richer Exa text for page A1.", "score": 0.80, "provider": "exa"},
        {"url": "https://vendor.example.com/b", "title": "B", "content": "Vendor B", "score": 0.84, "provider": "tavily"},
        {"url": "https://vendor.example.com/c", "title": "C", "content": "Vendor C", "score": 0.83, "provider": "tavily"},
        {"url": "https://arxiv.org/abs/1", "title": "Paper", "content": "Empirical scaling benchmarks.", "score": 0.78, "provider": "exa"},
    ]
    balanced = ultra_deep_research.dedupe_and_balance_sources(
        raw_sources, query="PostgreSQL scaling benchmarks", max_per_domain=2, top_n=4
    )
    urls = [s["url"] for s in balanced]
    # Canonical duplicate /a merged cleanly and kept richer content
    assert len([u for u in urls if "vendor.example.com/a" in u]) == 1
    assert any("Much richer Exa text" in s["content"] for s in balanced)
    # Domain cap (<=2 per vendor.example.com) lets arxiv.org enter top 4
    assert "https://arxiv.org/abs/1" in urls
    # .html / non-.html variants of identical URL canonicalize to the same key
    assert ultra_deep_research.canonicalize_url("https://leaper.dev/blog/post.html") == ultra_deep_research.canonicalize_url(
        "https://www.leaper.dev/blog/post/"
    )


def test_ultra_deep_pipeline_triggers_only_from_ui_flag_not_keywords(monkeypatch):
    from app.cache import get_cache_manager

    get_cache_manager().clear_all()
    hybrid._query_cache.clear()
    exa_calls = []
    tavily_calls = []
    closed_calls = []

    monkeypatch.setattr(Config, "EXA_API_KEY", "exa_test_ui_key")
    monkeypatch.setattr(
        hybrid,
        "search_open_domain",
        lambda q, top_k=5, search_depth="basic", **kw: (
            tavily_calls.append((q, top_k, kw.get("topic", "general")))
            or [{"title": f"Tavily {i}", "url": f"https://docs{i}.example.org/p", "content": f"Detailed official specification paragraph {i} " * 25, "score": 0.88} for i in range(top_k)]
        ),
    )
    monkeypatch.setattr(
        hybrid,
        "search_exa_domain",
        lambda q, top_k=6, **kw: (
            exa_calls.append((q, top_k))
            or [{"title": f"Exa Paper {i}", "url": f"https://arxiv.org/abs/{i}", "content": f"Neural research paper benchmark {i} " * 25, "score": 0.90, "provider": "exa"} for i in range(top_k)]
        ),
    )
    monkeypatch.setattr(
        hybrid,
        "search_closed_domain",
        lambda *a, **kw: closed_calls.append(a) or [],
    )
    monkeypatch.setattr(hybrid, "search_graph_rag", lambda *a, **kw: closed_calls.append(a) or [])
    monkeypatch.setattr(hybrid, "rerank_with_cohere", lambda q, srcs, top_n=12: srcs[:top_n])
    monkeypatch.setattr(hybrid, "_call_unified_llm", lambda *a, **kw: "")

    async def fake_stream(sys_p, user_p, temp, max_tok, model=None):
        yield "## Executive Summary\n\nSynthesized across Tavily and Exa [1][2]."

    monkeypatch.setattr(hybrid, "_stream_unified_llm", fake_stream)

    # 1. Keyword-heavy query WITHOUT UI toggle (`deep_research=False`) must NOT run Ultra Deep Research
    normal_res = asyncio.run(
        hybrid.hybrid_search(
            question="Compare the latest 2026 vector databases comprehensive benchmark tradeoffs",
            user_id="u_no_ui",
            search_type="hybrid",
            deep_research=False,
        )
    )
    assert exa_calls == []
    assert not normal_res["routing_metadata"].get("ultra_deep_research")

    # 2. UI toggle (`deep_research=True`) launches 3-lane parallel Tavily + Exa pipeline cleanly
    get_cache_manager().clear_all()
    hybrid._query_cache.clear()
    ultra_evs = []

    async def collect_ultra():
        async for ev in hybrid.hybrid_search_stream(
            question="Evaluate GPU KV-cache quantization techniques in 2026",
            user_id="u_ui_ultra",
            search_type="hybrid",
            deep_research=True,
            available_documents=[],
        ):
            ultra_evs.append(ev)

    asyncio.run(collect_ultra())
    stages = [e["stage"] for e in ultra_evs if e["type"] == "status"]
    done_ev = next(e for e in ultra_evs if e["type"] == "done")

    assert "planning_research" in stages
    assert "searching_lanes" in stages
    assert "synthesizing_report" in stages
    assert len(tavily_calls) >= 2
    assert len(exa_calls) == 1 and exa_calls[0][1] == 6
    assert closed_calls == []  # strict per-chat PDF isolation preserved
    assert done_ev["routing_metadata"]["ultra_deep_research"] is True
    assert set(done_ev["routing_metadata"]["providers_used"]) == {"exa", "tavily"}
    assert len(done_ev["routing_metadata"]["research_lanes"]) == 3
