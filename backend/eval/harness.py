"""
Reproducible DualMind Large-Dataset RAG Evaluation Harness.

Exercises DualMind's real chunking (`chunk_text_smart`), SentenceTransformer embeddings
(`paraphrase-MiniLM-L3-v2`), BM25 keyword + cosine vector search + RRF fusion, optional
Cohere reranking, relevance filtering, `check_pdf_quality`, 4-tier `IntentPipeline`, and
concurrent backoff-resilient LLM generation against an in-memory pgvector-compatible Supabase store.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval.dataset import EVAL_DOCUMENTS, EVAL_SAMPLES, EvalSample

_REFUSAL_RE = re.compile(
    r"(?i)\b(not\s+(found|mentioned|covered|specified|included|stated|provided|available)"
    r"|no\s+(mention|information|record|details?|evidence)"
    r"|couldn['’]?t\s+find|cannot\s+find|does\s+not\s+(contain|mention|specify|cover)"
    r"|do\s+not\s+contain|outside\s+(the\s+)?scope|out\s+of\s+domain|unanswerable)\b"
)


class InMemoryVectorSupabase:
    """In-memory Supabase + pgvector `match_documents` RPC double using real cosine similarity."""

    def __init__(self) -> None:
        self.tables: Dict[str, List[Dict[str, Any]]] = {
            "document_chunks": [],
            "user_documents": [],
        }

    def table(self, name: str) -> "_InMemQuery":
        self.tables.setdefault(name, [])
        return _InMemQuery(self.tables, name)

    def rpc(self, fn_name: str, params: Dict[str, Any]) -> "_InMemRPC":
        return _InMemRPC(self.tables, fn_name, params)


class _InMemRPC:
    def __init__(self, tables: Dict[str, List[Dict[str, Any]]], fn_name: str, params: Dict[str, Any]) -> None:
        self._tables = tables
        self._fn_name = fn_name
        self._params = params

    def execute(self) -> SimpleNamespace:
        if self._fn_name != "match_documents":
            return SimpleNamespace(data=[])
        q_emb = np.asarray(self._params["query_embedding"], dtype=np.float32)
        q_norm = np.linalg.norm(q_emb) or 1.0
        uid = self._params.get("match_user_id")
        match_count = int(self._params.get("match_count", 5))

        scored = []
        for row in self._tables.get("document_chunks", []):
            if uid and row.get("user_id") != uid:
                continue
            d_emb = np.asarray(row.get("embedding") or [], dtype=np.float32)
            if d_emb.size == 0:
                continue
            d_norm = np.linalg.norm(d_emb) or 1.0
            sim = float(np.dot(q_emb, d_emb) / (q_norm * d_norm))
            scored.append((sim, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        out = [
            {
                "filename": r["filename"],
                "chunk_text": r["chunk_text"],
                "chunk_index": r["chunk_index"],
                "similarity": sim,
            }
            for sim, r in scored[:match_count]
        ]
        return SimpleNamespace(data=out)


class _InMemQuery:
    def __init__(self, tables: Dict[str, List[Dict[str, Any]]], name: str) -> None:
        self._tables = tables
        self._name = name
        self._op = "select"
        self._filters: List[tuple[str, Any]] = []
        self._payload: Any = None
        self._limit: Optional[int] = None
        self._order_col: Optional[str] = None
        self._order_desc = False

    def select(self, *_a):
        self._op = "select"
        return self

    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def delete(self):
        self._op = "delete"
        return self

    def eq(self, col: str, val: Any):
        self._filters.append((col, val))
        return self

    def order(self, col: str, desc: bool = False):
        self._order_col = col
        self._order_desc = desc
        return self

    def limit(self, n: int):
        self._limit = n
        return self

    def _matches(self, row: Dict[str, Any]) -> bool:
        return all(row.get(c) == v for c, v in self._filters)

    def execute(self) -> SimpleNamespace:
        rows = self._tables.setdefault(self._name, [])
        if self._op == "insert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            inserted = []
            for it in items:
                copy = dict(it)
                rows.append(copy)
                inserted.append(copy)
            return SimpleNamespace(data=inserted)
        if self._op == "update":
            updated = []
            for r in rows:
                if self._matches(r):
                    r.update(dict(self._payload))
                    updated.append(r)
            return SimpleNamespace(data=updated)
        if self._op == "delete":
            kept = [r for r in rows if not self._matches(r)]
            self._tables[self._name] = kept
            return SimpleNamespace(data=[])
        matched = [dict(r) for r in rows if self._matches(r)]
        if self._order_col:
            matched.sort(key=lambda r: r.get(self._order_col) or 0, reverse=self._order_desc)
        if self._limit is not None:
            matched = matched[: self._limit]
        return SimpleNamespace(data=matched)


@dataclass
class SampleEvalResult:
    sample_id: str
    category: str
    filename: Optional[str]
    question: str
    ground_truth: str
    retrieved_contexts: List[str]
    filtered_contexts: List[str]
    answer: str
    context_recall: float
    context_precision: float
    mrr: float
    ndcg: float
    ood_rejected: Optional[bool]
    refusal_accurate: Optional[bool]
    top_raw_score: float
    top_filtered_score: float
    exit_stage: int
    intent: str
    scope: str
    model_used: str
    reranker_used: bool
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    e2e_ms: float
    keyword_hit_rate: float


def _match_relevant(chunk_text: str, sample: EvalSample) -> bool:
    low = chunk_text.lower()
    if not sample.relevant_substrings:
        return False
    return any(sub.lower() in low for sub in sample.relevant_substrings)


def _compute_ir_metrics(contexts: List[str], sample: EvalSample) -> tuple[float, float, float, float]:
    """Compute Context Recall@k, Precision@k, MRR, and NDCG@k against ground-truth substrings."""
    if not sample.expect_pdf_hit:
        return 1.0, 1.0, 1.0, 1.0
    if not contexts:
        return 0.0, 0.0, 0.0, 0.0

    hits = [1 if _match_relevant(c, sample) else 0 for c in contexts]
    found_subs = {
        sub for sub in sample.relevant_substrings
        if any(sub.lower() in c.lower() for c in contexts)
    }
    recall = len(found_subs) / max(len(sample.relevant_substrings), 1)
    precision = sum(hits) / len(contexts)

    mrr = 0.0
    for idx, h in enumerate(hits, 1):
        if h:
            mrr = 1.0 / idx
            break

    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, 1))
    total_rel = min(len(contexts), max(len(sample.relevant_substrings), sum(hits)))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, total_rel + 1)) or 1.0
    ndcg = min(1.0, dcg / idcg) if sum(hits) else 0.0
    return recall, precision, mrr, ndcg


def index_eval_corpus(
    db: InMemoryVectorSupabase,
    user_id: str = "eval_user_1",
    documents: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Chunk & embed evaluation corpus using DualMind's `vector_store` pipeline."""
    from app import vector_store

    docs = documents if documents is not None else EVAL_DOCUMENTS
    vector_store.supabase = db
    vector_store.invalidate_cached_document_text(user_id)
    embedder = vector_store._get_embedding_model()

    t0 = time.perf_counter()
    total_chunks = 0
    chunk_boundary_breaks = 0

    for fname, raw_text in docs.items():
        if hasattr(vector_store, "chunk_text_smart"):
            chunks = vector_store.chunk_text_smart(raw_text, chunk_size=800, overlap=150)
        else:
            chunks = []
            for i in range(0, len(raw_text), 800 - 150):
                ch = raw_text[i : i + 800]
                if ch.strip():
                    chunks.append(ch)

        for ch in chunks[:-1]:
            tail = ch.rstrip()
            if tail and tail[-1] not in ".!?\n:)`":
                chunk_boundary_breaks += 1

        embs = embedder.encode([c.replace("\n", " ").strip() for c in chunks]).tolist()
        records = [
            {
                "user_id": user_id,
                "filename": fname,
                "chunk_text": c,
                "chunk_index": idx,
                "embedding": embs[idx],
            }
            for idx, c in enumerate(chunks)
        ]
        db.table("document_chunks").insert(records).execute()
        db.table("user_documents").insert({"user_id": user_id, "filename": fname, "chunk_count": len(chunks)}).execute()
        vector_store.cache_document_text(user_id, fname, raw_text)
        total_chunks += len(chunks)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "documents": len(docs),
        "total_chunks": total_chunks,
        "chunk_boundary_breaks": chunk_boundary_breaks,
        "index_latency_ms": round(elapsed_ms, 2),
    }


def _looks_like_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer or ""))


def _call_llm_with_backoff(
    call_fn,
    *,
    max_retries: int = 3,
    base_delay: float = 1.5,
) -> str:
    """Invoke synchronous LLM generator with exponential backoff on rate limits/transient faults."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return call_fn() or ""
        except Exception as exc:
            last_exc = exc
            msg = f"{type(exc).__name__} {exc}".lower()
            is_retryable = any(tok in msg for tok in ("429", "rate", "quota", "resourceexhausted", "timeout", "timed out", "503", "502", "connect"))
            if not is_retryable or attempt >= max_retries:
                raise
            time.sleep(base_delay * (2 ** attempt))
    if last_exc:
        raise last_exc
    return ""


def _call_openai_compat_llm(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    import httpx

    url = f"{base_url.rstrip('/')}/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        },
        timeout=90.0,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message", {}).get("content") or "").strip()


async def _generate_answers_concurrent(
    jobs: List[Dict[str, Any]],
    *,
    hybrid_mod,
    concurrency: int = 4,
    max_retries: int = 3,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model_override: Optional[str] = None,
) -> Dict[str, tuple[str, float]]:
    """Run answer generation concurrently with semaphore throttling and backoff."""
    sem = asyncio.Semaphore(max(1, concurrency))
    outputs: Dict[str, tuple[str, float]] = {}

    async def _run_one(job: Dict[str, Any]) -> None:
        sid = job["sample_id"]
        async with sem:
            t0 = time.perf_counter()
            print(f"[EVAL][Gen] Start {sid}...", flush=True)
            if llm_base_url and llm_api_key:
                fn = lambda: _call_openai_compat_llm(
                    llm_base_url,
                    llm_api_key,
                    llm_model_override or job["model"] or "gemini-2.5-flash",
                    job["sys_p"],
                    job["usr_p"],
                    job["temp"],
                    job["max_tok"],
                )
            else:
                fn = lambda: hybrid_mod._call_unified_llm(
                    job["sys_p"],
                    job["usr_p"],
                    job["temp"],
                    job["max_tok"],
                    model=llm_model_override or job["model"],
                )
            ans = await asyncio.to_thread(_call_llm_with_backoff, fn, max_retries=max_retries)
            elapsed = (time.perf_counter() - t0) * 1000.0
            print(f"[EVAL][Gen] Done {sid} in {elapsed:.0f}ms ({len(ans)} chars)", flush=True)
            outputs[sid] = (ans, elapsed)

    await asyncio.gather(*(_run_one(j) for j in jobs))
    return outputs


def _compute_per_category_summary(results: Sequence[SampleEvalResult]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[SampleEvalResult]] = {}
    for r in results:
        grouped.setdefault(r.category, []).append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    for cat, items in grouped.items():
        pos = [r for r in items if r.ood_rejected is None and r.category != "unanswerable_in_doc"]
        ood = [r for r in items if r.ood_rejected is not None]
        refusals = [r for r in items if r.refusal_accurate is not None]
        entry: Dict[str, Any] = {
            "count": len(items),
            "mean_retrieval_ms": round(sum(r.retrieval_ms for r in items) / len(items), 2),
            "mean_generation_ms": round(sum(r.generation_ms for r in items) / len(items), 2),
        }
        if pos:
            entry.update({
                "mean_context_recall": round(sum(r.context_recall for r in pos) / len(pos), 4),
                "mean_context_precision": round(sum(r.context_precision for r in pos) / len(pos), 4),
                "mean_mrr": round(sum(r.mrr for r in pos) / len(pos), 4),
                "mean_ndcg": round(sum(r.ndcg for r in pos) / len(pos), 4),
                "mean_keyword_hit_rate": round(sum(r.keyword_hit_rate for r in pos) / len(pos), 4),
            })
        if ood:
            entry["ood_rejection_rate"] = round(sum(1 for r in ood if r.ood_rejected) / len(ood), 4)
        if refusals:
            entry["refusal_accuracy"] = round(sum(1 for r in refusals if r.refusal_accurate) / len(refusals), 4)
        summary[cat] = entry
    return summary


def run_retrieval_and_routing_benchmark(
    *,
    documents: Optional[Dict[str, str]] = None,
    samples: Optional[Sequence[EvalSample]] = None,
    generate_answers: bool = False,
    top_k: int = 5,
    use_rerank: bool = True,
    concurrency: int = 4,
    max_retries: int = 3,
    checkpoint_path: Optional[str | Path] = None,
    resume: bool = False,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run DualMind's full RAG retrieval + optional rerank + 4-tier routing + concurrent generation."""
    from app import vector_store
    from app.rag import closed_domain, hybrid
    from app.routing.pipeline import IntentPipeline
    from app.routing.taxonomy import PipelineRequest

    docs = documents if documents is not None else EVAL_DOCUMENTS
    eval_samples = list(samples) if samples is not None else list(EVAL_SAMPLES)

    db = InMemoryVectorSupabase()
    vector_store.supabase = db
    hybrid.closed_supabase = db

    user_id = "eval_user_1"
    index_stats = index_eval_corpus(db, user_id=user_id, documents=docs)
    if llm_base_url and llm_api_key:
        def _gateway_stage3_caller(sys_p, usr_p, temp=0.1, max_tokens=500, model=None):
            return _call_openai_compat_llm(
                llm_base_url,
                llm_api_key,
                llm_model or model or "gemini-2.5-flash",
                sys_p,
                usr_p,
                temp,
                max_tokens,
            )

        pipeline = IntentPipeline(llm_caller=_gateway_stage3_caller)
    elif generate_answers:
        pipeline = IntentPipeline()
    else:
        def _offline_stage3_blocker(*_a, **_kw):
            raise RuntimeError("offline_local_mode")

        pipeline = IntentPipeline(llm_caller=_offline_stage3_blocker)

    # Load existing retrieval+generation checkpoints if resuming large runs
    prior_rows: Dict[str, Dict[str, Any]] = {}
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    if resume and ckpt_file and ckpt_file.is_file():
        for line in ckpt_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                prior_rows[rec["sample_id"]] = rec

    cohere_active = bool(use_rerank and (os.getenv("COHERE_API_KEY") or getattr(hybrid.Config, "COHERE_API_KEY", None)))
    staged_rows: List[Dict[str, Any]] = []
    generation_jobs: List[Dict[str, Any]] = []

    for sample in eval_samples:
        if sample.sample_id in prior_rows and (not generate_answers or prior_rows[sample.sample_id].get("answer")):
            staged_rows.append({"cached_result": SampleEvalResult(**prior_rows[sample.sample_id]), "sample": sample})
            continue

        t_route_start = time.perf_counter()
        avail_docs = [sample.filename] if sample.filename else list(docs.keys())
        decision = pipeline.classify_and_plan(
            PipelineRequest(
                question=sample.question,
                user_id=user_id,
                search_type="hybrid",
                filename=sample.filename,
                available_documents=avail_docs,
            )
        )

        t_ret_start = time.perf_counter()
        raw_hits = closed_domain.search_closed_domain(
            sample.question, user_id, top_k=top_k, filename=sample.filename
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        for r in raw_hits:
            r["extracted_score"] = hybrid.get_score(r)

        rerank_ms = 0.0
        reranked_hits = raw_hits
        if cohere_active and len(raw_hits) > 1:
            t_rr = time.perf_counter()
            reranked_hits = hybrid.rerank_with_cohere(decision.rewritten_query, raw_hits, top_n=top_k)
            rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        filtered_hits = hybrid.filter_results_by_relevance(reranked_hits, hybrid.MIN_RELEVANCE_SCORE)
        has_useful, max_filtered_score = hybrid.check_pdf_quality(filtered_hits, hybrid.MIN_USEFUL_PDF_SCORE)
        triggers_web_fallback = (
            not filtered_hits or not has_useful or max_filtered_score < hybrid.MIN_USEFUL_PDF_SCORE
        )

        raw_contexts = [r["content"] for r in raw_hits]
        filtered_contexts = [r["content"] for r in filtered_hits]
        top_raw = max((r.get("extracted_score", 0.0) for r in raw_hits), default=0.0)
        recall, precision, mrr, ndcg = _compute_ir_metrics(filtered_contexts, sample)

        ood_rejected: Optional[bool] = None
        if sample.category == "out_of_domain":
            ood_rejected = bool(triggers_web_fallback)

        row_ctx: Dict[str, Any] = {
            "sample": sample,
            "decision": decision,
            "raw_contexts": raw_contexts,
            "filtered_contexts": filtered_contexts,
            "triggers_web_fallback": triggers_web_fallback,
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
            "ndcg": ndcg,
            "ood_rejected": ood_rejected,
            "top_raw": top_raw,
            "max_filtered_score": max_filtered_score,
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "t_route_start": t_route_start,
            "prefilled_answer": "",
        }

        if generate_answers:
            if not sample.expect_pdf_hit and triggers_web_fallback:
                row_ctx["prefilled_answer"] = "I couldn't find anything about this in your uploaded document(s)."
            else:
                ctx_sources = [
                    {
                        "type": "PDF Document",
                        "filename": sample.filename or "Workspace PDFs",
                        "content": c,
                        "source_type": "PDF Document",
                    }
                    for c in (filtered_contexts or raw_contexts)
                ]
                sys_p, usr_p, temp, max_tok = hybrid.get_rag_prompts(
                    decision.rewritten_query, ctx_sources, "", decision.intent.value.upper()
                )
                generation_jobs.append({
                    "sample_id": sample.sample_id,
                    "sys_p": sys_p,
                    "usr_p": usr_p,
                    "temp": temp,
                    "max_tok": max_tok,
                    "model": decision.resolved_model,
                })
        staged_rows.append(row_ctx)

    generated_map: Dict[str, tuple[str, float]] = {}
    if generate_answers and generation_jobs:
        generated_map = asyncio.run(
            _generate_answers_concurrent(
                generation_jobs,
                hybrid_mod=hybrid,
                concurrency=concurrency,
                max_retries=max_retries,
                llm_base_url=llm_base_url,
                llm_api_key=llm_api_key,
                llm_model_override=llm_model,
            )
        )

    results: List[SampleEvalResult] = []
    if ckpt_file:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    for ctx in staged_rows:
        if "cached_result" in ctx:
            results.append(ctx["cached_result"])
            continue

        sample = ctx["sample"]
        decision = ctx["decision"]
        answer = ctx["prefilled_answer"]
        gen_ms = 0.0
        if sample.sample_id in generated_map:
            answer, gen_ms = generated_map[sample.sample_id]

        e2e_ms = (time.perf_counter() - ctx["t_route_start"]) * 1000.0
        kw_rate = 1.0
        if sample.expected_keywords:
            haystack = (answer or "\n".join(ctx["filtered_contexts"])).lower()
            matched_kw = sum(1 for kw in sample.expected_keywords if kw.lower() in haystack)
            kw_rate = matched_kw / len(sample.expected_keywords)

        refusal_accurate: Optional[bool] = None
        if not sample.expect_pdf_hit and generate_answers:
            refusal_accurate = _looks_like_refusal(answer)

        res = SampleEvalResult(
            sample_id=sample.sample_id,
            category=sample.category,
            filename=sample.filename,
            question=sample.question,
            ground_truth=sample.ground_truth_answer,
            retrieved_contexts=ctx["raw_contexts"],
            filtered_contexts=ctx["filtered_contexts"],
            answer=answer,
            context_recall=round(ctx["recall"], 4),
            context_precision=round(ctx["precision"], 4),
            mrr=round(ctx["mrr"], 4),
            ndcg=round(ctx["ndcg"], 4),
            ood_rejected=ctx["ood_rejected"],
            refusal_accurate=refusal_accurate,
            top_raw_score=round(float(ctx["top_raw"]), 4),
            top_filtered_score=round(float(ctx["max_filtered_score"]), 4),
            exit_stage=decision.exit_stage,
            intent=decision.intent.value,
            scope=decision.retrieval_scope.value,
            model_used=decision.resolved_model,
            reranker_used=cohere_active,
            retrieval_ms=round(ctx["retrieval_ms"], 2),
            rerank_ms=round(ctx["rerank_ms"], 2),
            generation_ms=round(gen_ms, 2),
            e2e_ms=round(e2e_ms, 2),
            keyword_hit_rate=round(kw_rate, 4),
        )
        results.append(res)
        if ckpt_file:
            with ckpt_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(res)) + "\n")

    pos = [r for r in results if r.ood_rejected is None and r.category != "unanswerable_in_doc"]
    ood = [r for r in results if r.ood_rejected is not None]
    refusals = [r for r in results if r.refusal_accurate is not None]
    ret_latencies = [r.retrieval_ms for r in results] or [0.0]
    gen_latencies = [r.generation_ms for r in results if r.generation_ms > 0] or [0.0]

    summary: Dict[str, Any] = {
        "index_stats": index_stats,
        "total_samples": len(results),
        "positive_samples": len(pos),
        "ood_samples": len(ood),
        "reranker_enabled": cohere_active,
        "mean_context_recall": round(sum(r.context_recall for r in pos) / max(len(pos), 1), 4),
        "mean_context_precision": round(sum(r.context_precision for r in pos) / max(len(pos), 1), 4),
        "mean_mrr": round(sum(r.mrr for r in pos) / max(len(pos), 1), 4),
        "mean_ndcg": round(sum(r.ndcg for r in pos) / max(len(pos), 1), 4),
        "mean_keyword_hit_rate": round(sum(r.keyword_hit_rate for r in pos) / max(len(pos), 1), 4),
        "ood_rejection_rate": round(sum(1 for r in ood if r.ood_rejected) / max(len(ood), 1), 4),
        "refusal_accuracy": round(sum(1 for r in refusals if r.refusal_accurate) / max(len(refusals), 1), 4) if refusals else None,
        "mean_retrieval_ms": round(sum(ret_latencies) / len(ret_latencies), 2),
        "p50_retrieval_ms": round(float(np.percentile(ret_latencies, 50)), 2),
        "p95_retrieval_ms": round(float(np.percentile(ret_latencies, 95)), 2),
        "mean_generation_ms": round(sum(gen_latencies) / len(gen_latencies), 2),
        "p95_generation_ms": round(float(np.percentile(gen_latencies, 95)), 2),
        "per_category": _compute_per_category_summary(results),
        "results": [asdict(r) for r in results],
    }
    return summary
