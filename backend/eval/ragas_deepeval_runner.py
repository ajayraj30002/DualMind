"""
DualMind Production-Scale RAG Evaluation Pipeline (DeepEval + Ragas + Retrieval Efficiency).

Usage:
  # 1. Fast local retrieval, chunking, routing, and OOD efficiency eval across full corpus (0 LLM calls)
  backend/.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode local

  # 2. Custom large external JSONL + PDF folder
  backend/.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode local --dataset path/to/eval.jsonl --docs-dir path/to/pdfs

  # 3. Full end-to-end DeepEval + Ragas LLM-as-judge eval with concurrency, checkpoints & quality gates
  backend/.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode full --concurrency 4 --resume --strict-gates
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure UTF-8 stdout on Windows consoles so Unicode prints never fail
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval.dataset import filter_samples, load_custom_dataset
from eval.harness import run_retrieval_and_routing_benchmark


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return default


async def _retry_async(coro_factory, *, max_retries: int = 3, base_delay: float = 1.5):
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            last_exc = exc
            msg = f"{type(exc).__name__} {exc}".lower()
            is_retryable = any(tok in msg for tok in ("429", "rate", "quota", "resourceexhausted", "timeout", "timed out", "503", "502", "connect"))
            if not is_retryable or attempt >= max_retries:
                raise
            await asyncio.sleep(base_delay * (2 ** attempt))
    if last_exc:
        raise last_exc


def preflight_judge_keys(
    *,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    live_probe: bool = True,
) -> Dict[str, Any]:
    """Validate API credentials before running large paid LLM/judge evaluation batches."""
    import httpx

    status: Dict[str, Any] = {
        "provider": None,
        "gemini_present": bool(gemini_api_key),
        "openai_present": bool(openai_api_key),
        "cohere_present": bool(os.getenv("COHERE_API_KEY")),
        "base_url": openai_base_url,
        "ok": False,
        "error": None,
    }
    if not gemini_api_key and not openai_api_key:
        status["error"] = "Neither GEMINI_API_KEY nor OPENAI_API_KEY is configured in environment/.env."
        return status

    if openai_api_key:
        status["provider"] = "openai_compat" if openai_base_url else "openai"
        if not live_probe:
            status["ok"] = True
            return status
        try:
            endpoint = f"{(openai_base_url or 'https://api.openai.com/v1').rstrip('/')}/chat/completions"
            probe_model = model_name if openai_base_url else "gpt-4o-mini"
            resp = httpx.post(
                endpoint,
                headers={"Authorization": f"Bearer {openai_api_key}", "Content-Type": "application/json"},
                json={"model": probe_model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 4},
                timeout=30.0,
            )
            if resp.status_code < 400:
                status["ok"] = True
                return status
            status["error"] = f"OpenAI/gateway key check returned HTTP {resp.status_code}: {resp.text[:200]}"
            return status
        except Exception as exc:
            status["error"] = f"OpenAI/gateway preflight failed: {exc}"
            return status

    status["provider"] = "gemini"
    if not (gemini_api_key.startswith("AIza") or gemini_api_key.startswith("AQ.")):
        status["error"] = (
            f"GEMINI_API_KEY prefix '{gemini_api_key[:4]}...' is unrecognized (expected 'AIza...' or Google AI Studio 'AQ....'). "
            "Configure a valid GEMINI_API_KEY or OPENAI_API_KEY before running --mode full."
        )
        return status

    if not live_probe:
        status["ok"] = True
        return status

    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        resp = httpx.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": gemini_api_key},
            json={"contents": [{"parts": [{"text": "ping"}]}], "generationConfig": {"maxOutputTokens": 4}},
            timeout=10.0,
        )
        if resp.status_code < 400:
            status["ok"] = True
            return status
        status["error"] = f"Gemini key check returned HTTP {resp.status_code}: {resp.text[:200]}"
        return status
    except Exception as exc:
        status["error"] = f"Gemini preflight failed: {exc}"
        return status


def _load_jsonl_checkpoint(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["sample_id"]] = rec
    return cache


def _aggregate_by_category(per_sample: List[Dict[str, Any]], metric_keys: List[str]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in per_sample:
        grouped.setdefault(row.get("category") or "unknown", []).append(row)
    out: Dict[str, Dict[str, float]] = {}
    for cat, rows in grouped.items():
        out[cat] = {
            k: round(sum(_safe_float(r.get(k)) for r in rows) / max(len(rows), 1), 4)
            for k in metric_keys
        }
    return out


def _extract_json_block(raw: str) -> str:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        return txt[first : last + 1]
    return txt


def _build_gateway_deepeval_model(
    model_name: str,
    api_key: str,
    base_url: str,
    sem: Optional[asyncio.Semaphore] = None,
):
    """DeepEvalBaseLLM adapter for OpenAI-compatible gateways without `response_format` support (e.g. WRAP)."""
    import httpx
    from deepeval.models.base_model import DeepEvalBaseLLM

    class _GatewayDeepEvalLLM(DeepEvalBaseLLM):
        def __init__(self) -> None:
            self._model = model_name
            self._api_key = api_key
            self._endpoint = f"{base_url.rstrip('/')}/chat/completions"

        def load_model(self):
            return self

        def get_model_name(self) -> str:
            return self._model

        def _build_payload(self, prompt: str, schema: Any = None) -> Dict[str, Any]:
            content = prompt
            if schema is not None:
                try:
                    schema_json = json.dumps(schema.model_json_schema())
                except Exception:
                    schema_json = ""
                content = (
                    f"{prompt}\n\n"
                    "Return ONLY a single valid JSON object matching the schema below, with no markdown prose:\n"
                    f"{schema_json}"
                )
            return {
                "model": self._model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "stream": False,
            }

        def generate(self, prompt: str, schema: Any = None, **_kw):
            resp = httpx.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json=self._build_payload(prompt, schema),
                timeout=90.0,
            )
            resp.raise_for_status()
            text = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
            if schema is not None:
                return schema.model_validate_json(_extract_json_block(text))
            return text

        async def _post_async(self, prompt: str, schema: Any = None):
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    self._endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                    json=self._build_payload(prompt, schema),
                )
            resp.raise_for_status()
            text = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
            if schema is not None:
                return schema.model_validate_json(_extract_json_block(text))
            return text

        async def a_generate(self, prompt: str, schema: Any = None, **_kw):
            if sem is not None:
                async with sem:
                    return await self._post_async(prompt, schema)
            return await self._post_async(prompt, schema)

    return _GatewayDeepEvalLLM()


async def run_deepeval_suite_async(
    samples: List[Dict[str, Any]],
    *,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    concurrency: int = 3,
    max_retries: int = 3,
    checkpoint_path: Optional[str | Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Score RAG answers and retrieved contexts using DeepEval metrics concurrently."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from deepeval.models import GeminiModel
    from deepeval.test_case import LLMTestCase

    sem = asyncio.Semaphore(max(1, concurrency))
    judge: Any
    if openai_api_key and openai_base_url:
        judge = _build_gateway_deepeval_model(model_name, openai_api_key, openai_base_url, sem=sem)
    elif openai_api_key:
        judge = "gpt-4o-mini"
    elif gemini_api_key:
        judge = GeminiModel(model=model_name, api_key=gemini_api_key, temperature=0.0)
    else:
        raise RuntimeError("DeepEval judge requires a valid GEMINI_API_KEY or OPENAI_API_KEY.")

    metric_classes = [
        FaithfulnessMetric,
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
    ]
    metric_names = [cls.__name__ for cls in metric_classes]

    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    prior = _load_jsonl_checkpoint(ckpt_file) if resume else {}
    if ckpt_file:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    per_sample: List[Dict[str, Any]] = []
    low_scoring: List[Dict[str, Any]] = []

    async def _score_row(row: Dict[str, Any]) -> Dict[str, Any]:
        sid = row["sample_id"]
        if sid in prior:
            return prior[sid]

        ctxs = row.get("filtered_contexts") or row.get("retrieved_contexts") or [""]
        tc = LLMTestCase(
            input=row["question"],
            actual_output=row.get("answer") or "",
            expected_output=row.get("ground_truth") or "",
            retrieval_context=ctxs,
        )
        metrics = [cls(model=judge, threshold=0.7, async_mode=True, include_reason=True) for cls in metric_classes]
        rec: Dict[str, Any] = {"sample_id": sid, "category": row.get("category", "factual_rag")}

        async def _eval_metric(m):
            name = m.__class__.__name__

            async def _measure_one():
                if hasattr(m, "a_measure"):
                    await m.a_measure(tc)
                else:
                    m.measure(tc)

            await _retry_async(_measure_one, max_retries=max_retries)
            val = round(_safe_float(getattr(m, "score", 0.0)), 4)
            rec[name] = val
            if val < 0.7:
                low_scoring.append({
                    "sample_id": sid,
                    "metric": name,
                    "score": val,
                    "reason": str(getattr(m, "reason", ""))[:220],
                })

        if concurrency <= 1:
            for m in metrics:
                await _eval_metric(m)
        else:
            await asyncio.gather(*(_eval_metric(m) for m in metrics))

        if ckpt_file:
            with ckpt_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(f"[EVAL][DeepEval] Scored {sid}", flush=True)
        return rec

    positive_rows = [
        r for r in samples
        if r.get("ood_rejected") is None and r.get("category") != "unanswerable_in_doc"
    ]
    if concurrency <= 1:
        per_sample = [await _score_row(r) for r in positive_rows]
    else:
        per_sample = list(await asyncio.gather(*(_score_row(r) for r in positive_rows)))

    means = {
        name: round(sum(_safe_float(r.get(name)) for r in per_sample) / max(len(per_sample), 1), 4)
        for name in metric_names
    }
    return {
        "means": means,
        "per_category": _aggregate_by_category(per_sample, metric_names),
        "low_scoring_samples": low_scoring[:25],
        "per_sample": per_sample,
    }


def run_deepeval_suite(
    samples: List[Dict[str, Any]],
    *,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    concurrency: int = 3,
    max_retries: int = 3,
    checkpoint_path: Optional[str | Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Synchronous wrapper around `run_deepeval_suite_async`."""
    return asyncio.run(
        run_deepeval_suite_async(
            samples,
            gemini_api_key=gemini_api_key,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            model_name=model_name,
            concurrency=concurrency,
            max_retries=max_retries,
            checkpoint_path=checkpoint_path,
            resume=resume,
        )
    )


async def run_ragas_suite(
    samples: List[Dict[str, Any]],
    *,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    concurrency: int = 3,
    max_retries: int = 3,
    checkpoint_path: Optional[str | Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Score RAG faithfulness, relevancy, context precision, and recall using Ragas v0.4 collections."""
    from ragas.embeddings import GoogleEmbeddings, OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    if openai_api_key:
        from openai import AsyncOpenAI

        oai_client = AsyncOpenAI(api_key=openai_api_key, base_url=openai_base_url) if openai_base_url else AsyncOpenAI(api_key=openai_api_key)
        target_model = model_name if openai_base_url else "gpt-4o-mini"
        if openai_base_url:
            import instructor
            from ragas.embeddings import HuggingFaceEmbeddings

            r_llm = llm_factory(target_model, provider="openai", client=oai_client, mode=instructor.Mode.MD_JSON)
            r_emb = HuggingFaceEmbeddings(model="sentence-transformers/paraphrase-MiniLM-L3-v2")
        else:
            r_llm = llm_factory(target_model, provider="openai", client=oai_client)
            r_emb = OpenAIEmbeddings(client=oai_client, model="text-embedding-3-small")
    elif gemini_api_key:
        from google import genai

        g_client = genai.Client(api_key=gemini_api_key)
        r_llm = llm_factory(model_name, provider="google", client=g_client)
        r_emb = GoogleEmbeddings(client=g_client, model="gemini-embedding-001")
    else:
        raise RuntimeError("Ragas judge requires a valid GEMINI_API_KEY or OPENAI_API_KEY.")

    m_faith = Faithfulness(llm=r_llm)
    m_rel = AnswerRelevancy(llm=r_llm, embeddings=r_emb)
    m_prec = ContextPrecision(llm=r_llm)
    m_rec = ContextRecall(llm=r_llm)
    metric_keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    prior = _load_jsonl_checkpoint(ckpt_file) if resume else {}
    if ckpt_file:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _score_one(row: Dict[str, Any]) -> Dict[str, Any]:
        sid = row["sample_id"]
        if sid in prior:
            return prior[sid]

        ctxs = row.get("filtered_contexts") or row.get("retrieved_contexts") or [""]
        ans = row.get("answer") or ""
        ref = row.get("ground_truth") or ""

        if concurrency <= 1:
            r_f = await _retry_async(lambda: m_faith.ascore(user_input=row["question"], response=ans, retrieved_contexts=ctxs), max_retries=max_retries)
            r_a = await _retry_async(lambda: m_rel.ascore(user_input=row["question"], response=ans), max_retries=max_retries)
            r_p = await _retry_async(lambda: m_prec.ascore(user_input=row["question"], reference=ref, retrieved_contexts=ctxs), max_retries=max_retries)
            r_c = await _retry_async(lambda: m_rec.ascore(user_input=row["question"], retrieved_contexts=ctxs, reference=ref), max_retries=max_retries)
        else:
            async with sem:
                r_f, r_a, r_p, r_c = await _retry_async(
                    lambda: asyncio.gather(
                        m_faith.ascore(user_input=row["question"], response=ans, retrieved_contexts=ctxs),
                        m_rel.ascore(user_input=row["question"], response=ans),
                        m_prec.ascore(user_input=row["question"], reference=ref, retrieved_contexts=ctxs),
                        m_rec.ascore(user_input=row["question"], retrieved_contexts=ctxs, reference=ref),
                    ),
                    max_retries=max_retries,
                )

        rec = {
            "sample_id": sid,
            "category": row.get("category", "factual_rag"),
            "faithfulness": round(_safe_float(r_f.value), 4),
            "answer_relevancy": round(_safe_float(r_a.value), 4),
            "context_precision": round(_safe_float(r_p.value), 4),
            "context_recall": round(_safe_float(r_c.value), 4),
        }
        if ckpt_file:
            with ckpt_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(f"[EVAL][Ragas] Scored {sid}", flush=True)
        return rec

    positive_rows = [
        r for r in samples
        if r.get("ood_rejected") is None and r.get("category") != "unanswerable_in_doc"
    ]
    if concurrency <= 1:
        per_sample = [await _score_one(r) for r in positive_rows]
    else:
        per_sample = list(await asyncio.gather(*(_score_one(r) for r in positive_rows)))

    means = {
        k: round(sum(_safe_float(r.get(k)) for r in per_sample) / max(len(per_sample), 1), 4)
        for k in metric_keys
    }
    return {
        "means": means,
        "per_category": _aggregate_by_category(per_sample, metric_keys),
        "per_sample": per_sample,
    }


def evaluate_quality_gates(
    report: Dict[str, Any],
    *,
    min_recall: float = 0.90,
    min_mrr: float = 0.85,
    min_ood: float = 0.90,
    min_faithfulness: float = 0.80,
    min_answer_relevancy: float = 0.75,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Check automated release quality gates against retrieval + LLM-judge metrics."""
    ret = report["retrieval"]
    checks: List[Dict[str, Any]] = [
        {"gate": "mean_context_recall", "threshold": min_recall, "actual": ret["mean_context_recall"]},
        {"gate": "mean_mrr", "threshold": min_mrr, "actual": ret["mean_mrr"]},
        {"gate": "ood_rejection_rate", "threshold": min_ood, "actual": ret["ood_rejection_rate"]},
    ]
    if report.get("deepeval"):
        de = report["deepeval"]["means"]
        checks.append({"gate": "deepeval_faithfulness", "threshold": min_faithfulness, "actual": de.get("FaithfulnessMetric", 0.0)})
        checks.append({"gate": "deepeval_answer_relevancy", "threshold": min_answer_relevancy, "actual": de.get("AnswerRelevancyMetric", 0.0)})
    if report.get("ragas"):
        rg = report["ragas"]["means"]
        checks.append({"gate": "ragas_faithfulness", "threshold": min_faithfulness, "actual": rg.get("faithfulness", 0.0)})
        checks.append({"gate": "ragas_answer_relevancy", "threshold": min_answer_relevancy, "actual": rg.get("answer_relevancy", 0.0)})

    for c in checks:
        c["passed"] = float(c["actual"]) >= float(c["threshold"])
    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def format_markdown_report(report: Dict[str, Any]) -> str:
    ret = report["retrieval"]
    idx = ret["index_stats"]
    lines = [
        "# DualMind RAG Evaluation Report",
        f"Generated: `{report['generated_at']}` | Mode: `{report['mode']}` | Samples: `{ret.get('total_samples', len(ret['results']))}`",
        "",
        "## 1. Indexing & Retrieval Efficiency",
        f"- **Corpus:** {idx['documents']} documents, {idx['total_chunks']} chunks (boundary breaks: {idx['chunk_boundary_breaks']})",
        f"- **Index latency:** {idx['index_latency_ms']} ms | **Cohere Reranker:** {'ON' if ret.get('reranker_enabled') else 'OFF'}",
        f"- **Mean Context Recall@5:** {ret['mean_context_recall']}",
        f"- **Mean Context Precision@5:** {ret['mean_context_precision']}",
        f"- **MRR:** {ret['mean_mrr']} | **NDCG@5:** {ret['mean_ndcg']}",
        f"- **Expected Keyword Hit Rate:** {ret['mean_keyword_hit_rate']}",
        f"- **Out-of-Domain Rejection Rate:** {ret['ood_rejection_rate']} ({ret['ood_samples']} OOD/unanswerable cases)",
        f"- **Retrieval Latency:** mean {ret['mean_retrieval_ms']} ms | p50 {ret.get('p50_retrieval_ms', ret['mean_retrieval_ms'])} ms | p95 {ret['p95_retrieval_ms']} ms",
    ]
    if ret.get("refusal_accuracy") is not None:
        lines.append(f"- **Unanswerable/OOD Refusal Accuracy:** {ret['refusal_accuracy']} | **Generation Latency:** mean {ret.get('mean_generation_ms', 0.0)} ms | p95 {ret.get('p95_generation_ms', 0.0)} ms")

    if ret.get("per_category"):
        lines.extend([
            "",
            "## 2. Per-Category Breakdown",
            "| Category | Count | Recall | Prec | MRR | NDCG | OOD Rej | Ret (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cat, stats in ret["per_category"].items():
            lines.append(
                f"| `{cat}` | {stats['count']} | {stats.get('mean_context_recall', '-')} | "
                f"{stats.get('mean_context_precision', '-')} | {stats.get('mean_mrr', '-')} | "
                f"{stats.get('mean_ndcg', '-')} | {stats.get('ood_rejection_rate', '-')} | {stats['mean_retrieval_ms']} |"
            )

    if report.get("quality_gates"):
        qg = report["quality_gates"]
        lines.extend(["", f"## 3. Quality Gates ({'PASSED' if qg['passed'] else 'FAILED'})"])
        for c in qg["checks"]:
            lines.append(f"- **{'PASS' if c['passed'] else 'FAIL'}** `{c['gate']}`: `{c['actual']}` (min `{c['threshold']}`)")

    if report.get("deepeval"):
        lines.extend(["", "## 4. DeepEval Judge Scores", json.dumps(report["deepeval"]["means"], indent=2)])
        if report["deepeval"].get("low_scoring_samples"):
            lines.extend(["", "### DeepEval Low-Scoring Diagnostics", json.dumps(report["deepeval"]["low_scoring_samples"][:10], indent=2)])
    if report.get("ragas"):
        lines.extend(["", "## 5. Ragas Judge Scores", json.dumps(report["ragas"]["means"], indent=2)])

    lines.extend([
        "",
        "## 6. Per-Sample Results",
        "| Sample | Category | Recall | Prec | MRR | TopRaw | TopFilt | OOD Rej |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ])
    for r in ret["results"]:
        ood_str = "-" if r["ood_rejected"] is None else ("YES" if r["ood_rejected"] else "NO")
        lines.append(
            f"| `{r['sample_id']}` | {r['category']} | {r['context_recall']} | {r['context_precision']} | "
            f"{r['mrr']} | {r['top_raw_score']} | {r['top_filtered_score']} | {ood_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DualMind Large-Dataset RAG DeepEval + Ragas evaluation pipeline.")
    parser.add_argument("--mode", choices=["local", "full"], default="local")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", default=None, help="Optional JSON or JSONL dataset file path.")
    parser.add_argument("--docs-dir", default=None, help="Optional folder of .txt/.md/.pdf evaluation documents.")
    parser.add_argument("--categories", default=None, help="Comma-separated category filter.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample cap (deterministic random draw).")
    parser.add_argument("--concurrency", type=int, default=3, help="Concurrent LLM/judge requests in full mode.")
    parser.add_argument("--max-retries", type=int, default=3, help="Exponential backoff retries on 429/transient faults.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable Cohere reranking even if COHERE_API_KEY is set.")
    parser.add_argument("--openai-base-url", default=None, help="Optional OpenAI-compatible gateway URL (e.g. http://127.0.0.1:8000/v1 for WRAP).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint files inside checkpoint dir.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip live API key ping before full judge runs.")
    parser.add_argument("--out-dir", default=str(BACKEND_DIR / "eval" / "reports"))
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--min-mrr", type=float, default=0.85)
    parser.add_argument("--min-ood", type=float, default=0.90)
    parser.add_argument("--min-faithfulness", type=float, default=0.80)
    parser.add_argument("--min-answer-relevancy", type=float, default=0.75)
    parser.add_argument("--strict-gates", action="store_true", help="Exit 1 if any quality gate fails.")
    args = parser.parse_args()

    from app.config import Config

    docs, all_samples = load_custom_dataset(dataset_path=args.dataset, docs_dir=args.docs_dir)
    cats = [c.strip() for c in args.categories.split(",")] if args.categories else None
    samples = filter_samples(all_samples, categories=cats, max_samples=args.max_samples)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ret_ckpt = ckpt_dir / "retrieval_gen.jsonl"
    de_ckpt = ckpt_dir / "deepeval.jsonl"
    rg_ckpt = ckpt_dir / "ragas.jsonl"

    if not args.resume and ckpt_dir.exists():
        for p in (ret_ckpt, de_ckpt, rg_ckpt):
            if p.exists():
                p.unlink()

    gemini_key = Config.get_gemini_key()
    openai_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = args.openai_base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("EVAL_OPENAI_BASE_URL")

    if args.mode == "full":
        pf = preflight_judge_keys(
            gemini_api_key=gemini_key,
            openai_api_key=openai_key,
            openai_base_url=openai_base_url,
            model_name=args.model,
            live_probe=not args.skip_preflight,
        )
        if not pf["ok"]:
            print(f"[PREFLIGHT FAILED] {pf['error']}", file=sys.stderr)
            return 2

    generate = args.mode == "full"
    ret_summary = run_retrieval_and_routing_benchmark(
        documents=docs,
        samples=samples,
        generate_answers=generate,
        top_k=args.top_k,
        use_rerank=not args.no_rerank,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        checkpoint_path=ret_ckpt,
        resume=args.resume,
        llm_base_url=openai_base_url,
        llm_api_key=openai_key,
        llm_model=args.model if openai_base_url else None,
    )

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "retrieval": ret_summary,
        "deepeval": None,
        "ragas": None,
        "quality_gates": None,
    }

    if args.mode == "full":
        report["deepeval"] = run_deepeval_suite(
            ret_summary["results"],
            gemini_api_key=gemini_key,
            openai_api_key=openai_key,
            openai_base_url=openai_base_url,
            model_name=args.model,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
            checkpoint_path=de_ckpt,
            resume=args.resume,
        )
        report["ragas"] = asyncio.run(
            run_ragas_suite(
                ret_summary["results"],
                gemini_api_key=gemini_key,
                openai_api_key=openai_key,
                openai_base_url=openai_base_url,
                model_name=args.model,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
                checkpoint_path=rg_ckpt,
                resume=args.resume,
            )
        )

    gates_ok, gate_checks = evaluate_quality_gates(
        report,
        min_recall=args.min_recall,
        min_mrr=args.min_mrr,
        min_ood=args.min_ood,
        min_faithfulness=args.min_faithfulness,
        min_answer_relevancy=args.min_answer_relevancy,
    )
    report["quality_gates"] = {"passed": gates_ok, "checks": gate_checks}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_markdown_report(report)
    (out_dir / "latest_report.md").write_text(md, encoding="utf-8")
    print(md)
    if args.strict_gates and not gates_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
