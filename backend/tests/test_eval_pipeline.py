"""Tests for RAG optimizations and the DeepEval + Ragas evaluation pipeline."""
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import vector_store
from app.rag import hybrid
from eval.dataset import EVAL_DOCUMENTS, EVAL_SAMPLES, filter_samples, load_custom_dataset
from eval.harness import InMemoryVectorSupabase, _compute_ir_metrics, run_retrieval_and_routing_benchmark
from eval.ragas_deepeval_runner import (
    evaluate_quality_gates,
    format_markdown_report,
    preflight_judge_keys,
    run_deepeval_suite,
    run_ragas_suite,
)


class _DeterministicEmbedder:
    """Fast domain-semantic 384-d embedder for offline unit tests (zero network/model downloads)."""

    _CLUSTERS = (
        ("sla", "uptime", "credit", "99", "sku", "ingest", "409", "escalation", "renewal", "residency", "frankfurt", "p1", "p2", "tier"),
        ("gst", "nbfc", "nbfcs", "banking", "invoice", "invoices", "45", "irn", "crore", "rule", "credit", "cbic", "november", "72", "sez", "qr"),
        ("dualmind", "rapidocr", "ocr", "onnx", "embedding", "384", "minilm", "sha", "256", "cache", "semantic", "0.90", "stage", "rrf", "60"),
        ("policy", "pol", "sec", "804", "incident", "credential", "fido2", "security", "handbook", "pto", "travel", "parental", "wfh", "exp"),
        ("nimbus", "fy2025", "fy2026", "revenue", "margin", "ndr", "124", "148", "152", "78", "capex"),
        ("cardioshield", "ct", "902", "6mwd", "walk", "dsmb", "tox", "transaminase", "egfr", "serum", "80c", "40mg"),
        ("soc", "cc6", "cc7", "cc8", "trivy", "cve", "cvss", "worm", "365", "rto", "rpo", "a1"),
        ("kubernetes", "k8s", "crashloopbackoff", "137", "oomkilled", "worker", "2gi", "istio", "sse", "300s", "reindex", "hnsw", "rb"),
        ("ningbo", "rotterdam", "freight", "ocean", "air", "cargo", "hs", "8507", "8471", "demurrage", "log", "dem", "tariff"),
        ("termination", "offboarding", "iam", "hris", "confidentiality", "trade", "secret", "5", "year", "inventions", "exhibit"),
    )

    def encode(self, texts, **_kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        vecs = []
        for text in items:
            v = np.zeros(384, dtype=np.float32)
            toks = set(vector_store._tokenize(text, remove_stopwords=True))
            # Semantic cluster dimensions (dims 0..31)
            for idx, cluster in enumerate(self._CLUSTERS):
                hits = len(toks.intersection(cluster))
                if hits:
                    v[idx] += 2.5 * hits
            # Fine lexical signal (dims 32..383)
            for tok in toks:
                h = 32 + (abs(hash(tok)) % 352)
                v[h] += 1.0
            norm = np.linalg.norm(v)
            if norm > 0:
                v /= norm
            vecs.append(v)
        arr = np.vstack(vecs)
        return arr[0] if single else arr


def test_chunk_text_smart_preserves_sentence_and_paragraph_boundaries():
    p1 = "Section 1 SLA Policy. Monthly uptime commitment is 99.95% across all production clusters. Service credits start at 10%."
    p2 = "Section 2 Data Residency. EU tenant workspaces store vectors in eu-central-1 Frankfurt."
    p3 = "Section 3 Support Response. P1 incidents receive an initial response within 15 minutes."
    doc = "\n\n".join([p1, p2, p3])

    chunks = vector_store.chunk_text_smart(doc, chunk_size=160, overlap=40)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk[-1] in ".!?"
        assert "clusters" in chunk or "Frankfurt" in chunk or "minutes" in chunk


def test_chunk_text_smart_handles_long_paragraph_with_overlap():
    sentences = [f"Clause number {i} specifies compliance threshold {100 + i} for tenant audit logs." for i in range(1, 10)]
    long_para = " ".join(sentences)
    chunks = vector_store.chunk_text_smart(long_para, chunk_size=260, overlap=90)
    assert len(chunks) >= 3
    for idx in range(len(chunks) - 1):
        assert chunks[idx][-1] == "."
    # Overlap preserves adjacent sentence continuity
    assert "Clause number" in chunks[1]


def test_tokenize_removes_stopwords_but_keeps_codes_and_numbers():
    tokens = vector_store._tokenize("What is the overage rate for SKU-INGEST-409 and POL-SEC-804 in 2026?")
    for stopword in ("what", "is", "the", "for", "and", "in"):
        assert stopword not in tokens
    for expected in ("overage", "rate", "sku", "ingest", "409", "pol", "sec", "804", "2026"):
        assert expected in tokens


def test_keyword_search_filters_stopword_traps_and_scales_by_coverage(monkeypatch):
    db = InMemoryVectorSupabase()
    db.table("document_chunks").insert([
        {
            "user_id": "u1",
            "filename": "gst_circular.pdf",
            "chunk_index": 0,
            "chunk_text": "NBFCs and banking companies may issue tax invoices within 45 days of supply.",
            "embedding": [0.0] * 384,
        },
        {
            "user_id": "u1",
            "filename": "gst_circular.pdf",
            "chunk_index": 1,
            "chunk_text": "Registered suppliers with turnover above Rs 5 crore must generate an IRN e-invoice.",
            "embedding": [0.0] * 384,
        },
    ]).execute()
    monkeypatch.setattr(vector_store, "supabase", db)

    # Stopword-heavy out-of-domain query ("Who is the current CEO of Apple in this year?")
    ood_hits = vector_store.search_keyword_chunks(
        "Who is the current CEO of Apple in this year?",
        user_id="u1",
        top_k=5,
        filename="gst_circular.pdf",
    )
    assert ood_hits == []

    # High coverage query scores clearly stronger than single-token partial match
    multi_hits = vector_store.search_keyword_chunks(
        "NBFCs banking tax invoices 45 days",
        user_id="u1",
        top_k=5,
        filename="gst_circular.pdf",
    )
    partial_hits = vector_store.search_keyword_chunks(
        "banking quantum teleportation protocol alpha beta",
        user_id="u1",
        top_k=5,
        filename="gst_circular.pdf",
    )
    assert len(multi_hits) >= 1
    assert len(partial_hits) == 1
    assert multi_hits[0]["chunk_index"] == 0
    assert multi_hits[0]["keyword_score"] > partial_hits[0]["keyword_score"]


def test_search_similar_chunks_breaks_rrf_ties_by_calibrated_agreement(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "search_semantic_chunks",
        lambda *_a, **_kw: [
            {"filename": "arch.pdf", "chunk_index": 0, "content": "Generic overview", "similarity": 0.41},
            {"filename": "arch.pdf", "chunk_index": 1, "content": "RapidOCR fallback rule", "similarity": 0.52},
        ],
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunks",
        lambda *_a, **_kw: [
            {"filename": "arch.pdf", "chunk_index": 1, "content": "RapidOCR fallback rule", "keyword_score": 0.90},
            {"filename": "arch.pdf", "chunk_index": 0, "content": "Generic overview", "keyword_score": 0.20},
        ],
    )

    combined = vector_store.search_similar_chunks("When does RapidOCR trigger?", "u1", top_k=5, filename="arch.pdf")
    assert combined[0]["chunk_index"] == 1
    assert combined[0]["similarity"] > combined[1]["similarity"]
    assert "rrf_score" in combined[0]


def test_filter_results_by_relevance_prunes_weak_tail():
    hits = [
        {"content": "Exact match", "similarity": 0.78},
        {"content": "Strong second hop", "similarity": 0.52},
        {"content": "Weak noise tail", "similarity": 0.22},
    ]
    filtered = hybrid.filter_results_by_relevance(hits, min_score=0.2)
    contents = [h["content"] for h in filtered]
    assert "Exact match" in contents
    assert "Strong second hop" in contents
    assert "Weak noise tail" not in contents


def test_eval_dataset_and_ir_metrics_structure():
    categories = {s.category for s in EVAL_SAMPLES}
    assert {
        "factual_rag",
        "exact_keyword",
        "multi_hop",
        "near_miss_distractor",
        "cross_document",
        "unanswerable_in_doc",
        "out_of_domain",
    }.issubset(categories)
    assert len(EVAL_DOCUMENTS) >= 10
    assert len(EVAL_SAMPLES) >= 45
    assert any(s.filename is None for s in EVAL_SAMPLES)
    sample = next(s for s in EVAL_SAMPLES if s.sample_id == "sla_uptime_credit")
    rec, prec, mrr, ndcg = _compute_ir_metrics(
        ["ACME guarantees 99.95% monthly uptime availability; below 99.5%, a 25% credit applies."],
        sample,
    )
    assert rec == 1.0 and prec == 1.0 and mrr == 1.0 and ndcg == 1.0


def test_custom_dataset_loader_and_filtering(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.txt").write_text("Warranty Policy.\n\nAll hardware units carry a 36-month depot replacement warranty.", encoding="utf-8")
    ds_file = tmp_path / "samples.jsonl"
    ds_file.write_text(
        '{"sample_id":"w1","filename":"policy.txt","question":"How long is the warranty?","ground_truth":"36-month warranty","expected_keywords":["36-month"],"relevant_substrings":["36-month"],"category":"factual_rag"}\n'
        '{"sample_id":"w2","filename":"*","question":"What is Mars weather?","ground_truth":"OOD","category":"out_of_domain","expect_pdf_hit":false}\n',
        encoding="utf-8",
    )

    docs, samples = load_custom_dataset(ds_file, docs_dir=docs_dir)
    assert "policy.txt" in docs
    assert len(samples) == 2
    assert samples[1].filename is None
    assert samples[1].expect_pdf_hit is False

    only_ood = filter_samples(samples, categories=["out_of_domain"])
    assert len(only_ood) == 1 and only_ood[0].sample_id == "w2"
    capped = filter_samples(EVAL_SAMPLES, max_samples=10, seed=7)
    assert len(capped) == 10


def test_run_retrieval_and_routing_benchmark_offline(monkeypatch):
    # Ensure real app.rag.closed_domain is loaded even if an earlier test injected a stub module
    if getattr(sys.modules.get("app.rag.closed_domain"), "__file__", None) is None:
        monkeypatch.delitem(sys.modules, "app.rag.closed_domain", raising=False)
    from app.cache import get_cache_manager

    get_cache_manager().embedding_cache.clear()
    monkeypatch.setattr(vector_store, "_get_embedding_model", lambda: _DeterministicEmbedder())
    summary = run_retrieval_and_routing_benchmark(generate_answers=False, top_k=5, use_rerank=False)
    get_cache_manager().embedding_cache.clear()
    assert summary["total_samples"] == len(EVAL_SAMPLES)
    assert summary["index_stats"]["chunk_boundary_breaks"] == 0
    assert summary["ood_rejection_rate"] == 1.0
    assert summary["mean_context_recall"] >= 0.75

    md = format_markdown_report({
        "generated_at": "2026-12-16T00:00:00+00:00",
        "mode": "local",
        "retrieval": summary,
        "deepeval": {"means": {"FaithfulnessMetric": 0.95}},
        "ragas": {"means": {"faithfulness": 0.93}},
    })
    assert "DualMind RAG Evaluation Report" in md
    assert "DeepEval Judge Scores" in md
    assert "Ragas Judge Scores" in md


def test_deepeval_and_ragas_suite_wiring_with_mocked_judges(monkeypatch):
    # Inject lightweight stub modules so tests verify DeepEval & Ragas suite wiring even without eval venv active
    class _FakeMetric:
        def __init__(self, **_kw):
            self.score = 0.92
        def measure(self, _tc):
            self.score = 0.92

    fake_de = types.ModuleType("deepeval")
    fake_de_metrics = types.ModuleType("deepeval.metrics")
    for name in ("FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualPrecisionMetric", "ContextualRecallMetric", "ContextualRelevancyMetric"):
        setattr(fake_de_metrics, name, type(name, (_FakeMetric,), {}))
    fake_de_models = types.ModuleType("deepeval.models")
    fake_de_models.GeminiModel = lambda **_kw: object()
    fake_de_tc = types.ModuleType("deepeval.test_case")
    fake_de_tc.LLMTestCase = lambda **kw: SimpleNamespace(**kw)

    monkeypatch.setitem(sys.modules, "deepeval", fake_de)
    monkeypatch.setitem(sys.modules, "deepeval.metrics", fake_de_metrics)
    monkeypatch.setitem(sys.modules, "deepeval.models", fake_de_models)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", fake_de_tc)

    rows = [
        {
            "sample_id": "s1",
            "question": "What is the SLA?",
            "answer": "99.95% uptime.",
            "ground_truth": "99.95% monthly uptime.",
            "filtered_contexts": ["ACME guarantees 99.95% monthly uptime."],
            "ood_rejected": None,
        },
        {
            "sample_id": "s_ood",
            "question": "CEO of Apple?",
            "answer": "Not found.",
            "ground_truth": "",
            "filtered_contexts": [],
            "ood_rejected": True,
        },
    ]

    de_out = run_deepeval_suite(rows, gemini_api_key="test-key")
    assert len(de_out["per_sample"]) == 1
    assert de_out["means"]["FaithfulnessMetric"] == 0.92

    class _FakeRagasMetric:
        def __init__(self, **_kw):
            pass
        async def ascore(self, **_kw):
            return SimpleNamespace(value=0.89)

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = lambda **_kw: object()
    fake_google.genai = fake_genai
    fake_ragas = types.ModuleType("ragas")
    fake_ragas_emb = types.ModuleType("ragas.embeddings")
    fake_ragas_emb.GoogleEmbeddings = lambda **_kw: object()
    fake_ragas_emb.OpenAIEmbeddings = lambda **_kw: object()
    fake_ragas_llms = types.ModuleType("ragas.llms")
    fake_ragas_llms.llm_factory = lambda *_a, **_kw: object()
    fake_ragas_cols = types.ModuleType("ragas.metrics.collections")
    for name in ("Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall"):
        setattr(fake_ragas_cols, name, _FakeRagasMetric)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "ragas", fake_ragas)
    monkeypatch.setitem(sys.modules, "ragas.embeddings", fake_ragas_emb)
    monkeypatch.setitem(sys.modules, "ragas.llms", fake_ragas_llms)
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", fake_ragas_cols)

    rg_out = asyncio.run(run_ragas_suite(rows, gemini_api_key="test-key"))
    assert len(rg_out["per_sample"]) == 1
    assert rg_out["means"]["faithfulness"] == 0.89


def test_preflight_keys_checkpoint_resume_and_quality_gates(tmp_path):
    assert preflight_judge_keys(gemini_api_key=None, openai_api_key=None, live_probe=False)["ok"] is False
    bad_fmt = preflight_judge_keys(gemini_api_key="invalid_prefix_123", openai_api_key=None, live_probe=False)
    assert bad_fmt["ok"] is False and "unrecognized" in bad_fmt["error"]
    assert preflight_judge_keys(gemini_api_key="AQ.Abc123validFormat", openai_api_key=None, live_probe=False)["ok"] is True
    assert preflight_judge_keys(gemini_api_key="AIzaDummyKeyForTest12345", openai_api_key=None, live_probe=False)["ok"] is True

    ckpt = tmp_path / "ragas.jsonl"
    ckpt.write_text(
        '{"sample_id":"s_cached","category":"factual_rag","faithfulness":0.95,"answer_relevancy":0.91,"context_precision":0.9,"context_recall":1.0}\n',
        encoding="utf-8",
    )
    from eval.ragas_deepeval_runner import _load_jsonl_checkpoint
    loaded = _load_jsonl_checkpoint(ckpt)
    assert loaded["s_cached"]["faithfulness"] == 0.95

    passed, checks = evaluate_quality_gates(
        {
            "retrieval": {"mean_context_recall": 0.95, "mean_mrr": 0.92, "ood_rejection_rate": 1.0},
            "deepeval": {"means": {"FaithfulnessMetric": 0.88, "AnswerRelevancyMetric": 0.85}},
            "ragas": {"means": {"faithfulness": 0.86, "answer_relevancy": 0.84}},
        }
    )
    assert passed is True and len(checks) == 7

    from eval.ragas_deepeval_runner import _extract_json_block
    assert _extract_json_block("```json\n{\"verdict\": \"yes\"}\n```") == "{\"verdict\": \"yes\"}"
    compat_pf = preflight_judge_keys(openai_api_key="wrap_key", openai_base_url="http://127.0.0.1:8000/v1", live_probe=False)
    assert compat_pf["ok"] is True and compat_pf["provider"] == "openai_compat"

    failed, _ = evaluate_quality_gates(
        {
            "retrieval": {"mean_context_recall": 0.65, "mean_mrr": 0.92, "ood_rejection_rate": 1.0},
            "deepeval": None,
            "ragas": None,
        },
        min_recall=0.90,
    )
    assert failed is False
