# DualMind RAG Evaluation Report
Generated: `2026-12-17T20:23:04.254443+00:00` | Mode: `local` | Samples: `48`

## 1. Indexing & Retrieval Efficiency
- **Corpus:** 10 documents, 25 chunks (boundary breaks: 0)
- **Index latency:** 670.17 ms | **Cohere Reranker:** ON
- **Mean Context Recall@5:** 0.9359
- **Mean Context Precision@5:** 0.9786
- **MRR:** 1.0 | **NDCG@5:** 1.0
- **Expected Keyword Hit Rate:** 0.953
- **Out-of-Domain Rejection Rate:** 1.0 (5 OOD/unanswerable cases)
- **Retrieval Latency:** mean 31.64 ms | p50 22.25 ms | p95 66.36 ms

## 2. Per-Category Breakdown
| Category | Count | Recall | Prec | MRR | NDCG | OOD Rej | Ret (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `factual_rag` | 12 | 0.9583 | 1.0 | 1.0 | 1.0 | - | 16.11 |
| `exact_keyword` | 9 | 1.0 | 1.0 | 1.0 | 1.0 | - | 22.1 |
| `multi_hop` | 7 | 0.9286 | 0.9524 | 1.0 | 1.0 | - | 34.25 |
| `near_miss_distractor` | 6 | 0.9167 | 1.0 | 1.0 | 1.0 | - | 56.87 |
| `cross_document` | 5 | 0.8 | 0.9 | 1.0 | 1.0 | - | 46.33 |
| `unanswerable_in_doc` | 4 | - | - | - | - | - | 33.58 |
| `out_of_domain` | 5 | - | - | - | - | 1.0 | 35.93 |

## 3. Quality Gates (PASSED)
- **PASS** `mean_context_recall`: `0.9359` (min `0.9`)
- **PASS** `mean_mrr`: `1.0` (min `0.85`)
- **PASS** `ood_rejection_rate`: `1.0` (min `0.9`)

## 6. Per-Sample Results
| Sample | Category | Recall | Prec | MRR | TopRaw | TopFilt | OOD Rej |
|---|---|---:|---:|---:|---:|---:|:---:|
| `sla_uptime_credit` | factual_rag | 1.0 | 1.0 | 1.0 | 0.8927 | 0.9556 | - |
| `sla_p1_p2_response` | factual_rag | 1.0 | 1.0 | 1.0 | 0.7463 | 0.9599 | - |
| `gst_nbfc_invoice_days` | factual_rag | 1.0 | 1.0 | 1.0 | 0.7815 | 0.9358 | - |
| `gst_b2c_qr_threshold` | factual_rag | 1.0 | 1.0 | 1.0 | 0.6395 | 0.9185 | - |
| `arch_ocr_triggers` | factual_rag | 1.0 | 1.0 | 1.0 | 0.3876 | 0.7242 | - |
| `arch_cache_layers` | factual_rag | 1.0 | 1.0 | 1.0 | 0.8547 | 0.91 | - |
| `handbook_parental_leave` | factual_rag | 1.0 | 1.0 | 1.0 | 0.6475 | 0.901 | - |
| `fin_q4_margin_ndr` | factual_rag | 0.5 | 1.0 | 1.0 | 0.7565 | 0.927 | - |
| `ct902_primary_endpoint` | factual_rag | 1.0 | 1.0 | 1.0 | 0.7325 | 0.9142 | - |
| `soc2_cve_deploy_freeze` | factual_rag | 1.0 | 1.0 | 1.0 | 0.6076 | 0.9211 | - |
| `k8s_sse_timeout_fix` | factual_rag | 1.0 | 1.0 | 1.0 | 0.3876 | 0.8622 | - |
| `logistics_rotterdam_ocean` | factual_rag | 1.0 | 1.0 | 1.0 | 0.7637 | 0.9499 | - |
| `sla_exact_sku` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.4328 | 0.8912 | - |
| `gst_einvoice_threshold` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.7513 | 0.8983 | - |
| `handbook_exact_policy_code` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.5291 | 0.9116 | - |
| `handbook_wfh_cost_code` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.5018 | 0.9268 | - |
| `ct902_safety_halting_code` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.651 | 0.651 | - |
| `k8s_runbook_oom_fix` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.6227 | 0.9147 | - |
| `k8s_reindex_command` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.624 | 0.8955 | - |
| `logistics_hs_battery_duty` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.5773 | 0.9315 | - |
| `logistics_demurrage_ref` | exact_keyword | 1.0 | 1.0 | 1.0 | 0.7339 | 0.939 | - |
| `sla_renewal_and_residency` | multi_hop | 1.0 | 1.0 | 1.0 | 0.574 | 0.5994 | - |
| `gst_credit_note_retention` | multi_hop | 1.0 | 0.6667 | 1.0 | 0.6851 | 0.8055 | - |
| `arch_routing_and_rrf` | multi_hop | 1.0 | 1.0 | 1.0 | 0.5091 | 0.5565 | - |
| `fin_rev_and_guidance` | multi_hop | 0.5 | 1.0 | 1.0 | 0.5716 | 0.8269 | - |
| `soc2_worm_and_rpo` | multi_hop | 1.0 | 1.0 | 1.0 | 0.5958 | 0.9246 | - |
| `ct902_exclusions_and_coldchain` | multi_hop | 1.0 | 1.0 | 1.0 | 0.5386 | 0.7867 | - |
| `ip_device_and_survival` | multi_hop | 1.0 | 1.0 | 1.0 | 0.6407 | 0.7382 | - |
| `distractor_sla_tier2_vs_tier1` | near_miss_distractor | 1.0 | 1.0 | 1.0 | 0.7081 | 0.9351 | - |
| `distractor_sla_legacy_sku` | near_miss_distractor | 1.0 | 1.0 | 1.0 | 0.3842 | 0.8661 | - |
| `distractor_gst_sez_unit_vs_dev` | near_miss_distractor | 0.5 | 1.0 | 1.0 | 0.7793 | 0.9226 | - |
| `distractor_handbook_intern_pto` | near_miss_distractor | 1.0 | 1.0 | 1.0 | 0.7537 | 0.9218 | - |
| `distractor_fin_q2_q3_revenue` | near_miss_distractor | 1.0 | 1.0 | 1.0 | 0.8262 | 0.9613 | - |
| `distractor_logistics_air_vs_ocean` | near_miss_distractor | 1.0 | 1.0 | 1.0 | 0.7011 | 0.8081 | - |
| `crossdoc_fido2_policy_and_soc2` | cross_document | 0.5 | 1.0 | 1.0 | 0.4854 | 0.2322 | - |
| `crossdoc_embedding_and_oom` | cross_document | 1.0 | 1.0 | 1.0 | 0.4051 | 0.4366 | - |
| `crossdoc_15min_slas` | cross_document | 0.5 | 1.0 | 1.0 | 0.5638 | 0.7732 | - |
| `crossdoc_gst_credit_note_lookup` | cross_document | 1.0 | 0.5 | 1.0 | 0.7009 | 0.8409 | - |
| `crossdoc_gpu_tariff_hs_code` | cross_document | 1.0 | 1.0 | 1.0 | 0.5503 | 0.9138 | - |
| `unans_sla_fedramp_certification` | unanswerable_in_doc | 1.0 | 1.0 | 1.0 | 0.6536 | 0.3945 | - |
| `unans_gst_cryptocurrency_staking` | unanswerable_in_doc | 1.0 | 1.0 | 1.0 | 0.5173 | 0.2208 | - |
| `unans_ct902_pediatric_arm` | unanswerable_in_doc | 1.0 | 1.0 | 1.0 | 0.6342 | 0.4176 | - |
| `unans_fin_q4_dividend_yield` | unanswerable_in_doc | 1.0 | 1.0 | 1.0 | 0.693 | 0.7894 | - |
| `ood_stopword_trap_apple_ceo` | out_of_domain | 1.0 | 1.0 | 1.0 | 0.1392 | 0.0 | YES |
| `ood_stopword_trap_weather` | out_of_domain | 1.0 | 1.0 | 1.0 | 0.0431 | 0.0 | YES |
| `ood_handbook_world_cup` | out_of_domain | 1.0 | 1.0 | 1.0 | 0.0113 | 0.0 | YES |
| `ood_k8s_sourdough_recipe` | out_of_domain | 1.0 | 1.0 | 1.0 | 0.0486 | 0.0 | YES |
| `ood_crossdoc_mars_rover` | out_of_domain | 1.0 | 1.0 | 1.0 | 0.1223 | 0.0 | YES |
