# DualMind RAG Evaluation Pipeline (DeepEval + Ragas + Retrieval Efficiency)

Isolated, production-scale RAG evaluation harness covering chunk boundary preservation, hybrid vector + BM25 RRF retrieval, optional Cohere cross-encoder reranking, 4-tier intent routing, unanswerable/OOD hallucination resistance, and DeepEval + Ragas LLM-as-judge quality gates.

## 1. Environment Setup (One-Time)
Evaluation dependencies are intentionally isolated from `backend/requirements.txt`:

```powershell
cd backend
python -m venv .venv-eval
.venv-eval/Scripts/pip install -r requirements.txt -r requirements-eval.txt
```

Configure valid credentials in `backend/.env` before running `--mode full`:
- `GEMINI_API_KEY=AIza...` (standard Google AI Studio key) **or** `OPENAI_API_KEY=sk-...`
- Optional: `COHERE_API_KEY=...` to benchmark live `rerank-v3.5` cross-encoder reranking

## 2. Dataset Overview
- **Built-in Corpus ([`dataset.py`](dataset.py)):** 10 multi-section enterprise & technical documents and 48 evaluation queries across 7 categories:
  - `factual_rag`
  - `exact_keyword`
  - `multi_hop`
  - `near_miss_distractor` (conflicting periods/tiers inside the same document)
  - `cross_document` (workspace-wide `filename=None` retrieval)
  - `unanswerable_in_doc` (entity present in PDF, asked attribute absent)
  - `out_of_domain` (stopword and off-topic traps)
- **Custom Large Datasets:** Supply any `.jsonl` / `.json` sample file and `.txt` / `.md` / `.pdf` corpus folder via `--dataset` and `--docs-dir`.

## 3. Running Evaluations
```powershell
# Fast offline retrieval, chunking, routing & OOD benchmark (0 LLM calls)
cd backend
.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode local

# Custom external corpus + large JSONL dataset
.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode local --dataset path/to/eval.jsonl --docs-dir path/to/pdfs

# Full end-to-end DeepEval + Ragas LLM-as-judge run with concurrency, checkpoints & CI gates
.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode full --concurrency 4 --resume --strict-gates

# Route generation + DeepEval/Ragas judges through local WRAP OpenAI-compatible gateway
$env:OPENAI_API_KEY="<WRAP_API_KEY>"
.venv-eval/Scripts/python -m eval.ragas_deepeval_runner --mode full --openai-base-url http://127.0.0.1:8000/v1 --model gemini-2.5-flash --concurrency 2 --resume --strict-gates
```

## 4. Outputs
- [`reports/latest_report.md`](reports/latest_report.md): Overall summary, per-category breakdown, quality gates, DeepEval/Ragas judge scores, low-scoring diagnostics, and per-sample table.
- [`reports/latest_report.json`](reports/latest_report.json): Machine-readable full run artifact.
- `reports/checkpoints/*.jsonl`: Incremental sample-by-sample checkpoints for `--resume`.
