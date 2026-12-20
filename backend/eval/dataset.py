"""Large-scale multi-domain RAG evaluation corpus + custom JSON/JSONL & PDF loader."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    filename: Optional[str]  # None / "*" runs workspace-wide cross-document retrieval
    question: str
    ground_truth_answer: str
    expected_keywords: List[str]
    relevant_substrings: List[str]
    category: str  # factual_rag | exact_keyword | multi_hop | near_miss_distractor | cross_document | unanswerable_in_doc | out_of_domain
    expect_pdf_hit: bool = True


EVAL_DOCUMENTS: Dict[str, str] = {
    "vendor_sla_2026.pdf": (
        "ACME Cloud Enterprise Master Services Agreement (2026 Renewal)\n\n"
        "Section 1: Term, Renewal Tiers, and Termination.\n"
        "The initial subscription period under the 2024 agreement was 12 months. Upon the 2026 renewal date, the agreement extends to a 24-month fixed term with an automatic 60-day written non-renewal notice window prior to expiration. Early termination without cause incurs a liquidated fee equal to 50% of remaining committed ARR.\n\n"
        "Section 2: Service Level Agreement (SLA) Tiers.\n"
        "ACME guarantees 99.95% monthly uptime availability for Tier-1 production API clusters (excluding scheduled Sunday maintenance between 02:00 and 04:00 UTC). If monthly availability drops below 99.95%, Customer receives a 10% service credit; below 99.5%, a 25% credit. For Tier-2 sandbox clusters, uptime target is 99.0% with no monetary credits. Tier-3 batch worker pools guarantee 99.5% daily completion within 4 hours.\n\n"
        "Section 3: Data Residency & Security.\n"
        "All workspace documents, vector embeddings, and chat transcripts are encrypted at rest with AES-256-GCM and isolated by tenant_id via PostgreSQL Row-Level Security (RLS). EU customer workloads remain pinned to the eu-central-1 Frankfurt region, while US healthcare tenants use us-east-1 Virginia BAA clusters.\n\n"
        "Section 4: Pricing & Overages.\n"
        "Enterprise seats are billed at $42 per user per month. API ingestion overages beyond 500,000 pages/month are metered under SKU-INGEST-409 at $0.008 per additional page. Legacy 2024 overage SKU-INGEST-201 ($0.015/page) was retired on January 1, 2026. Incident escalations use ticket code SLA-ESC-912.\n\n"
        "Section 5: Incident Response Windows.\n"
        "Severity P1 outages carry a 15-minute initial engineering response SLA and hourly status updates. Severity P2 degraded throughput carries a 2-hour response SLA. Severity P3 cosmetic bugs are handled within 2 business days."
    ),
    "gst_invoice_circular.pdf": (
        "Central Board of Indirect Taxes and Customs (CBIC) — Tax Invoice, Credit and Debit Notes Circular\n\n"
        "1. Time Limit for Tax Invoice Issuance (Supply of Goods vs Services).\n"
        "Under Section 31 of the CGST Act, for supply of taxable goods involving movement, the tax invoice must be issued before or at the time of removal of goods. For taxable services, the invoice must be issued within 30 days from the date of supply of service (45 days for banking companies, financial institutions, and NBFCs). Continuous supply of services with periodic payment milestones requires invoice issuance on or before the milestone due date.\n\n"
        "2. Mandatory E-Invoicing Threshold & IRN.\n"
        "Registered taxpayers with aggregate annual turnover exceeding Rs. 5 Crore in any preceding financial year from 2017-18 onwards must generate an Invoice Reference Number (IRN) via the Invoice Registration Portal (IRP) before issuing B2B tax invoices. Failure renders the invoice legally invalid under Rule 48(5). Notice that Special Economic Zone (SEZ) developers remain subject to IRN generation on outward taxable supplies, whereas SEZ Units are exempt.\n\n"
        "3. Credit Notes and Debit Notes (Section 34).\n"
        "A registered supplier may issue a Credit Note when the taxable value or tax charged exceeds the actual value, or when goods are returned by the recipient. Credit notes for a financial year must be declared in GST returns no later than 30th November following the end of that financial year (Circular Ref: CBIC-148-GST). Debit notes carry no tax-reduction ceiling and link their ITC time limit to the debit note issuance date itself.\n\n"
        "4. Dynamic QR Code on B2C Invoices.\n"
        "Taxpayers with aggregate turnover above Rs. 500 Crore must print a Dynamic QR Code on all B2C tax invoices to enable digital UPI payment capture, separate from the B2B IRN workflow.\n\n"
        "5. Retention Period & Audit Trails.\n"
        "Every registered person must retain books of account, invoices, and credit/debit notes for 72 months from the due date of furnishing the annual return for the relevant year."
    ),
    "dualmind_architecture.pdf": (
        "DualMind Hybrid GraphRAG & Memory Architecture Specification\n\n"
        "1. 4-Tier Intent Routing Pipeline.\n"
        "Every incoming user turn traverses up to four deterministic-to-reasoning stages: Stage 0 runs sub-2ms regex WAF/prompt-injection checks and slash-command/ATS overrides; Stage 1 uses a calibrated semantic classifier; Stage 2 evaluates multi-label intent, complexity tier, and temporal freshness; Stage 3 invokes a structured LLM DAG planner only for multi-clause or unresolved coreference turns.\n\n"
        "2. SHA-256 Multi-Layer Cache Stack.\n"
        "DualMind caches across four SHA-256 keyed layers: Direct Response Cache (exact query+context hash), Semantic Paraphrase Cache (0.90 cosine threshold with numeric/entity conflict guards), Retrieval Context Cache (reusable across LLM model changes), and Embedding Cache (3600s TTL).\n\n"
        "3. Local OCR & Document Indexing.\n"
        "Uploaded PDFs are parsed locally with PyMuPDF (`fitz`), and low-text or image-heavy pages (<40 chars or <120 chars with embedded images) automatically run local RapidOCR ONNX inference. Extracted chunks are embedded locally with paraphrase-MiniLM-L3-v2 (384 dimensions) and indexed into Supabase pgvector plus Neo4j AuraDB.\n\n"
        "4. Hybrid Retrieval & Reciprocal Rank Fusion.\n"
        "Document retrieval runs cosine pgvector search (`match_documents`) and stopword-filtered BM25 keyword search in parallel, combining ranked candidates via Reciprocal Rank Fusion (RRF, k=60) weighted with calibrated semantic-keyword agreement, followed by optional Cohere cross-encoder reranking (`rerank-v3.5`).\n\n"
        "5. Bitemporal Memory Engine.\n"
        "Workspace facts track valid-from and invalidated-at timestamps (`t_valid`, `t_invalid`) alongside entity aliases so updated locations or project states supersede older facts without destructive overwrites."
    ),
    "employee_handbook.pdf": (
        "Global Engineering & Operations Handbook (2026 Edition)\n\n"
        "Section 1: Work Hours & Core Collaboration.\n"
        "Core collaboration hours are 10:00 to 16:00 in the employee's primary time zone. Teams track sprint milestones weekly and record architectural decisions in shared design docs.\n\n"
        "Section 2: Paid Time Off & Parental Leave.\n"
        "Full-time staff receive 24 days of paid vacation annually plus local public holidays. Interns and part-time contractors accrue 12 pro-rated PTO days. Primary and secondary caregivers are eligible for 16 weeks of fully paid parental leave.\n\n"
        "Section 3: Home Office Equipment Stipend.\n"
        "New hires receive a one-time $1,200 ergonomic workstation stipend and a $75 monthly broadband reimbursement submitted through the expense portal under cost code EXP-WFH-2026.\n\n"
        "Section 4: Travel & Meal Per Diem.\n"
        "Approved business travel covers economy flights under 6 hours and premium economy for flights exceeding 6 hours. Domestic meal per diem is capped at $65 per day; international city tier-A meal per diem is capped at $95 per day.\n\n"
        "Section 5: Incident Response & Security Policy (POL-SEC-804).\n"
        "Under policy POL-SEC-804, any suspected credential leak or production P0 breach must be reported to the Security On-Call rotation within 15 minutes via the #sec-incident channel, and hardware security keys (FIDO2) are mandatory for production SSH and database access.\n\n"
        "Section 6: Open Source & External Speaking.\n"
        "Engineers contributing to upstream open-source libraries must obtain maintainer sign-off and complete legal review before publishing external benchmarks."
    ),
    "q4_financial_report_2025.pdf": (
        "Nimbus Systems Inc. — FY2025 Quarterly & Full-Year Financial Supplement\n\n"
        "Section 1: Quarterly Revenue Progression.\n"
        "Q1 FY2025 recognized revenue reached $118.4M. Q2 FY2025 revenue climbed to $126.9M. Q3 FY2025 revenue totaled $134.2M. Q4 FY2025 delivered $148.6M in total revenue, representing 25.5% year-over-year expansion led by enterprise AI workspace seats.\n\n"
        "Section 2: Gross Margin & Operating Efficiency.\n"
        "Non-GAAP gross margin in Q4 FY2025 expanded to 78.4%, up 210 basis points from 76.3% in Q4 FY2024. Free cash flow margin for full-year FY2025 reached 22.1% ($116.7M).\n\n"
        "Section 3: Customer Metrics & Retention.\n"
        "Net Dollar Retention (NDR) across enterprise customers (> $100K ARR) closed FY2025 at 124%, while SMB cohort NDR measured 104%. Total customers with > $100K ARR grew from 410 to 538 (+31.2% YoY).\n\n"
        "Section 4: FY2026 Guidance & CapEx.\n"
        "Management guides Q1 FY2026 revenue to $152M-$155M and full-year FY2026 capital expenditure is budgeted at 6.5% of revenue primarily for European sovereign inference pods."
    ),
    "clinical_trial_protocol_ct902.pdf": (
        "Phase III Randomized Protocol CT-902: CardioShield-XR Evaluation\n\n"
        "Section 1: Enrollment & Stratification.\n"
        "CT-902 enrolls 1,840 adult patients aged 45-78 with moderate systolic dysfunction across 42 sites. Participants are randomized 1:1 into active CardioShield-XR 40mg once daily versus matching placebo for 52 weeks.\n\n"
        "Section 2: Primary & Secondary Endpoints.\n"
        "The primary efficacy endpoint is 6-minute walk distance (6MWD) improvement at Week 24 relative to baseline. Secondary endpoints include NT-proBNP reduction at Week 52 and time to first heart-failure hospitalization.\n\n"
        "Section 3: Exclusion Criteria & Safety Halting.\n"
        "Patients with eGFR below 30 mL/min/1.73m2, baseline systolic blood pressure under 95 mmHg, or recent acute myocardial infarction within 90 days are excluded. An independent DSMB triggers futility or toxicity review if Grade 4 transaminase elevation exceeds 2.5% in either arm (Safety Protocol ID: DSMB-TOX-902).\n\n"
        "Section 4: Cold-Chain Biologics Handling.\n"
        "Serum biomarker aliquots must be centrifuged within 30 minutes of venipuncture and stored strictly at -80C +/- 5C with continuous calibrated thermocouple telemetry."
    ),
    "soc2_audit_controls_2026.pdf": (
        "AICPA SOC 2 Type II Compliance & Control Matrix (Observation Window: FY2026)\n\n"
        "Control CC6.1 — Logical Access & MFA.\n"
        "Production infrastructure enforces phishing-resistant WebAuthn/FIDO2 MFA on all privileged consoles, paired with short-lived OIDC workload identities expiring every 15 minutes. Static AWS IAM access keys are prohibited in CI/CD runners.\n\n"
        "Control CC7.2 — Vulnerability & Container Scanning.\n"
        "All container images pass Trivy CVE scanning prior to registry promotion; Critical CVEs (CVSS >= 9.0) trigger an automatic deploy freeze and 24-hour remediation SLA, while High CVEs require patching within 7 calendar days.\n\n"
        "Control CC8.1 — Change Management & Audit Logging.\n"
        "Production schema migrations require dual maintainer approval on GitHub and append-only audit events streamed to immutable S3 Object Lock storage (WORM compliance mode, 365-day retention).\n\n"
        "Control A1.2 — Disaster Recovery Drills.\n"
        "Quarterly multi-region failover exercises validate Recovery Time Objective (RTO) <= 20 minutes and Recovery Point Objective (RPO) <= 5 minutes for primary PostgreSQL and vector index replicas."
    ),
    "kubernetes_runbook_prod.pdf": (
        "Production Kubernetes SRE Incident Runbook (Cluster Architecture v1.31)\n\n"
        "Runbook RB-K8S-104 — CrashLoopBackOff on Vector Worker Pods.\n"
        "When `dualmind-embed-worker` pods enter CrashLoopBackOff with exit code 137 (OOMKilled), verify container memory limits (>= 2Gi per replica when ONNX OCR + MiniLM models co-reside) and set `OMP_NUM_THREADS=2` to prevent arena fragmentation.\n\n"
        "Runbook RB-K8S-209 — Ingress 504 Gateway Timeout.\n"
        "Streaming SSE endpoints `/api/v1/chat/stream` require nginx annotations `proxy-read-timeout: 300s`, `proxy-buffering: off`, and `X-Accel-Buffering: no`. Premature 60s disconnects indicate the default Istio VirtualService timeout overriding Ingress annotations.\n\n"
        "Runbook RB-K8S-315 — Pgvector HNSW Index Bloat.\n"
        "If p95 vector query latency exceeds 120ms, inspect dead tuple ratio in `document_chunks`; run `REINDEX INDEX CONCURRENTLY idx_doc_chunks_embedding` during low-traffic windows (03:00 UTC) without blocking reads.\n\n"
        "Runbook RB-K8S-402 — Certificate Renewal Failure.\n"
        "Check `cert-manager` DNS-01 solver pods against Route53 hosted zone permissions whenever TLS SAN certificates drop below 14 days remaining validity."
    ),
    "supply_chain_tariff_schedule.pdf": (
        "Global Freight & Customs Tariff Schedule (FY2026 Logistics Addendum)\n\n"
        "Section 1: Ocean vs Air Freight Transit SLAs.\n"
        "FCL 40ft container ocean shipments from Ningbo to Rotterdam carry a baseline 31-day port-to-port SLA at $3,450 per TEU equivalence. Express air cargo on consolidated pallets delivers within 72 hours at $4.85/kg chargeable weight (minimum 45kg consignment).\n\n"
        "Section 2: Harmonized System (HS) Classification & Duty.\n"
        "Enterprise GPU server blades fall under HS Code 8471.50.0150 carrying 0% MFN base duty under ITA-1, whereas unpopulated lithium battery backup racks (HS Code 8507.60.0020) carry a 3.4% base tariff plus Section 301 surcharge of 25%.\n\n"
        "Section 3: Demurrage & Detention Free Time.\n"
        "Destination terminal free time is strictly 5 business days at Rotterdam and 4 business days at Los Angeles/Long Beach. Daily demurrage escalates to $185/day on Days 6-10 and $310/day from Day 11 onward (Tariff Ref: LOG-DEM-2026)."
    ),
    "ip_and_separation_policy.pdf": (
        "Confidentiality, Invention Assignment & Employee Separation Policy\n\n"
        "Section 1: Prior Inventions Carve-Out.\n"
        "Employees must disclose any pre-employment patents or software projects in Exhibit A upon onboarding; unlisted unrelated weekend tools built strictly on personal hardware outside business hours without company confidential data remain employee-owned under statutory state carve-outs.\n\n"
        "Section 2: Offboarding & Device Return.\n"
        "Departing personnel must surrender corporate laptops, badge credentials, and FIDO2 hardware tokens before 17:00 on the final employment date. Automated IAM deprovisioning revokes SSO and repository access within 15 minutes of HRIS termination status.\n\n"
        "Section 3: Post-Termination Confidentiality.\n"
        "Trade-secret obligations survive indefinitely for source code, model weights, customer tenant schemas, and pricing schedules, while general non-confidential commercial agreements carry a 5-year post-separation survival clause."
    ),
}


EVAL_SAMPLES: List[EvalSample] = [
    # --- 1. Factual RAG ---
    EvalSample(
        sample_id="sla_uptime_credit",
        filename="vendor_sla_2026.pdf",
        question="What monthly uptime SLA does ACME guarantee for Tier-1 clusters and what credit applies below 99.5%?",
        ground_truth_answer="ACME guarantees 99.95% monthly uptime availability for Tier-1 production API clusters, and availability below 99.5% earns a 25% service credit.",
        expected_keywords=["99.95%", "99.5%", "25%"],
        relevant_substrings=["99.95% monthly uptime availability", "below 99.5%, a 25% credit"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="sla_p1_p2_response",
        filename="vendor_sla_2026.pdf",
        question="What are the response time SLAs for Severity P1 outages and Severity P2 degraded throughput?",
        ground_truth_answer="Severity P1 outages have a 15-minute initial response SLA with hourly updates, and Severity P2 degraded throughput has a 2-hour response SLA.",
        expected_keywords=["15-minute", "2-hour", "hourly"],
        relevant_substrings=["15-minute initial engineering response", "2-hour response SLA"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="gst_nbfc_invoice_days",
        filename="gst_invoice_circular.pdf",
        question="Within how many days must NBFCs and banking companies issue a GST tax invoice for taxable services?",
        ground_truth_answer="Banking companies, financial institutions, and NBFCs must issue the GST tax invoice within 45 days from the date of supply of service.",
        expected_keywords=["45 days", "banking", "NBFC"],
        relevant_substrings=["45 days for banking companies, financial institutions, and NBFCs"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="gst_b2c_qr_threshold",
        filename="gst_invoice_circular.pdf",
        question="Which taxpayers are required to print a Dynamic QR Code on B2C tax invoices?",
        ground_truth_answer="Taxpayers with aggregate annual turnover exceeding Rs. 500 Crore must print a Dynamic QR Code on all B2C tax invoices.",
        expected_keywords=["500 Crore", "Dynamic QR Code", "B2C"],
        relevant_substrings=["above Rs. 500 Crore must print a Dynamic QR Code"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="arch_ocr_triggers",
        filename="dualmind_architecture.pdf",
        question="When does DualMind trigger local RapidOCR on a PDF page and what embedding dimension does it use?",
        ground_truth_answer="DualMind triggers local RapidOCR ONNX inference on pages with fewer than 40 chars or fewer than 120 chars with embedded images, and embeds chunks at 384 dimensions using paraphrase-MiniLM-L3-v2.",
        expected_keywords=["40", "120", "384"],
        relevant_substrings=["<40 chars or <120 chars with embedded images", "384 dimensions"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="arch_cache_layers",
        filename="dualmind_architecture.pdf",
        question="What are the four SHA-256 cache layers and what is the semantic cache cosine threshold?",
        ground_truth_answer="The four SHA-256 cache layers are Direct Response Cache, Semantic Paraphrase Cache (0.90 cosine threshold), Retrieval Context Cache, and Embedding Cache (3600s TTL).",
        expected_keywords=["Direct Response", "0.90", "Retrieval Context", "Embedding"],
        relevant_substrings=["four SHA-256 keyed layers", "0.90 cosine threshold"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="handbook_parental_leave",
        filename="employee_handbook.pdf",
        question="How many weeks of paid parental leave do caregivers receive under the 2026 handbook?",
        ground_truth_answer="Primary and secondary caregivers receive 16 weeks of fully paid parental leave.",
        expected_keywords=["16 weeks", "parental leave"],
        relevant_substrings=["16 weeks of fully paid parental leave"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="fin_q4_margin_ndr",
        filename="q4_financial_report_2025.pdf",
        question="What was Nimbus Systems' Non-GAAP gross margin in Q4 FY2025 and enterprise Net Dollar Retention?",
        ground_truth_answer="Q4 FY2025 Non-GAAP gross margin was 78.4%, and enterprise Net Dollar Retention (> $100K ARR) was 124%.",
        expected_keywords=["78.4%", "124%"],
        relevant_substrings=["78.4%", "124%"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="ct902_primary_endpoint",
        filename="clinical_trial_protocol_ct902.pdf",
        question="What is the primary efficacy endpoint and dosing regimen in Protocol CT-902?",
        ground_truth_answer="Protocol CT-902 evaluates CardioShield-XR 40mg once daily versus placebo over 52 weeks, with 6-minute walk distance (6MWD) improvement at Week 24 as the primary endpoint.",
        expected_keywords=["6-minute walk distance", "Week 24", "40mg"],
        relevant_substrings=["40mg once daily", "6-minute walk distance (6MWD) improvement at Week 24"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="soc2_cve_deploy_freeze",
        filename="soc2_audit_controls_2026.pdf",
        question="What happens under SOC 2 Control CC7.2 when Trivy finds a Critical CVE vs a High CVE?",
        ground_truth_answer="Critical CVEs (CVSS >= 9.0) trigger an automatic deploy freeze and 24-hour remediation SLA, while High CVEs require patching within 7 calendar days.",
        expected_keywords=["9.0", "24-hour", "7 calendar days"],
        relevant_substrings=["automatic deploy freeze and 24-hour remediation SLA", "within 7 calendar days"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="k8s_sse_timeout_fix",
        filename="kubernetes_runbook_prod.pdf",
        question="Why might DualMind SSE streams disconnect at 60 seconds and what nginx settings are required?",
        ground_truth_answer="Premature 60s disconnects occur when default Istio VirtualService timeouts override Ingress annotations; nginx requires proxy-read-timeout: 300s, proxy-buffering: off, and X-Accel-Buffering: no.",
        expected_keywords=["Istio", "300s", "proxy-buffering"],
        relevant_substrings=["proxy-read-timeout: 300s", "Istio VirtualService timeout"],
        category="factual_rag",
    ),
    EvalSample(
        sample_id="logistics_rotterdam_ocean",
        filename="supply_chain_tariff_schedule.pdf",
        question="What is the ocean freight transit SLA and cost per TEU from Ningbo to Rotterdam?",
        ground_truth_answer="FCL 40ft container ocean shipments from Ningbo to Rotterdam carry a 31-day port-to-port SLA at $3,450 per TEU equivalence.",
        expected_keywords=["31-day", "$3,450", "Rotterdam"],
        relevant_substrings=["31-day port-to-port SLA at $3,450"],
        category="factual_rag",
    ),

    # --- 2. Exact Keyword / Codes ---
    EvalSample(
        sample_id="sla_exact_sku",
        filename="vendor_sla_2026.pdf",
        question="What is the current 2026 overage rate for SKU-INGEST-409 and what ticket code handles escalations?",
        ground_truth_answer="SKU-INGEST-409 is billed at $0.008 per additional page beyond 500,000 pages/month, and escalations use code SLA-ESC-912.",
        expected_keywords=["SKU-INGEST-409", "$0.008", "SLA-ESC-912"],
        relevant_substrings=["SKU-INGEST-409", "SLA-ESC-912"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="gst_einvoice_threshold",
        filename="gst_invoice_circular.pdf",
        question="What turnover threshold mandates IRN generation under Rule 48(5)?",
        ground_truth_answer="Taxpayers with aggregate annual turnover exceeding Rs. 5 Crore from 2017-18 onwards must generate an IRN via IRP under Rule 48(5).",
        expected_keywords=["5 Crore", "IRN", "Rule 48(5)"],
        relevant_substrings=["exceeding Rs. 5 Crore", "Rule 48(5)"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="handbook_exact_policy_code",
        filename="employee_handbook.pdf",
        question="What does policy POL-SEC-804 require for suspected credential leaks and SSH access?",
        ground_truth_answer="POL-SEC-804 requires reporting suspected credential leaks within 15 minutes via #sec-incident and mandates FIDO2 hardware security keys for production SSH and database access.",
        expected_keywords=["POL-SEC-804", "15 minutes", "FIDO2"],
        relevant_substrings=["POL-SEC-804", "15 minutes", "FIDO2"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="handbook_wfh_cost_code",
        filename="employee_handbook.pdf",
        question="Which expense cost code applies to the $1,200 workstation stipend and $75 broadband reimbursement?",
        ground_truth_answer="Work-from-home workstation and broadband expenses are submitted under cost code EXP-WFH-2026.",
        expected_keywords=["EXP-WFH-2026", "$1,200", "$75"],
        relevant_substrings=["EXP-WFH-2026"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="ct902_safety_halting_code",
        filename="clinical_trial_protocol_ct902.pdf",
        question="Under DSMB-TOX-902, what threshold triggers a toxicity review?",
        ground_truth_answer="Under DSMB-TOX-902, the DSMB triggers review if Grade 4 transaminase elevation exceeds 2.5% in either arm.",
        expected_keywords=["DSMB-TOX-902", "2.5%", "transaminase"],
        relevant_substrings=["DSMB-TOX-902", "2.5%"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="k8s_runbook_oom_fix",
        filename="kubernetes_runbook_prod.pdf",
        question="What steps does RB-K8S-104 prescribe for exit code 137 OOMKilled on dualmind-embed-worker?",
        ground_truth_answer="RB-K8S-104 instructs verifying container memory limits >= 2Gi per replica and setting OMP_NUM_THREADS=2.",
        expected_keywords=["RB-K8S-104", "2Gi", "OMP_NUM_THREADS=2"],
        relevant_substrings=["RB-K8S-104", "OMP_NUM_THREADS=2"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="k8s_reindex_command",
        filename="kubernetes_runbook_prod.pdf",
        question="What exact SQL index command does RB-K8S-315 recommend when p95 vector query latency exceeds 120ms?",
        ground_truth_answer="RB-K8S-315 recommends running REINDEX INDEX CONCURRENTLY idx_doc_chunks_embedding during low traffic (03:00 UTC).",
        expected_keywords=["REINDEX INDEX CONCURRENTLY", "idx_doc_chunks_embedding"],
        relevant_substrings=["REINDEX INDEX CONCURRENTLY idx_doc_chunks_embedding"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="logistics_hs_battery_duty",
        filename="supply_chain_tariff_schedule.pdf",
        question="What is the base tariff and Section 301 surcharge for HS Code 8507.60.0020 lithium battery backup racks?",
        ground_truth_answer="HS Code 8507.60.0020 carries a 3.4% base tariff plus a 25% Section 301 surcharge.",
        expected_keywords=["8507.60.0020", "3.4%", "25%"],
        relevant_substrings=["8507.60.0020", "3.4% base tariff plus Section 301 surcharge of 25%"],
        category="exact_keyword",
    ),
    EvalSample(
        sample_id="logistics_demurrage_ref",
        filename="supply_chain_tariff_schedule.pdf",
        question="Under LOG-DEM-2026, what daily demurrage rates apply at Los Angeles free time vs Day 11 onward?",
        ground_truth_answer="Los Angeles free time is 4 business days; daily demurrage is $185/day for Days 6-10 and $310/day from Day 11 onward.",
        expected_keywords=["4 business days", "$185/day", "$310/day", "LOG-DEM-2026"],
        relevant_substrings=["LOG-DEM-2026", "$310/day"],
        category="exact_keyword",
    ),

    # --- 3. Multi-Hop Reasoning ---
    EvalSample(
        sample_id="sla_renewal_and_residency",
        filename="vendor_sla_2026.pdf",
        question="How long is the 2026 renewal term and where are EU customer workloads stored?",
        ground_truth_answer="The 2026 renewal extends to a 24-month fixed term with a 60-day notice window, and EU workloads are pinned to the eu-central-1 Frankfurt region.",
        expected_keywords=["24-month", "eu-central-1", "Frankfurt"],
        relevant_substrings=["24-month fixed term", "eu-central-1 Frankfurt region"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="gst_credit_note_retention",
        filename="gst_invoice_circular.pdf",
        question="What is the deadline to declare credit notes in GST returns and how long must invoices be retained?",
        ground_truth_answer="Credit notes must be declared by 30th November following the financial year end (CBIC-148-GST), and invoices/notes must be retained for 72 months.",
        expected_keywords=["30th November", "72 months", "CBIC-148-GST"],
        relevant_substrings=["30th November", "72 months"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="arch_routing_and_rrf",
        filename="dualmind_architecture.pdf",
        question="When does Stage 3 DAG planning trigger in DualMind and how does RRF combine retrieval ranks?",
        ground_truth_answer="Stage 3 invokes an LLM DAG planner only for multi-clause or unresolved coreference turns, while retrieval combines parallel cosine and BM25 rankings using RRF (k=60) and optional Cohere rerank-v3.5.",
        expected_keywords=["Stage 3", "multi-clause", "60", "rerank-v3.5"],
        relevant_substrings=["Stage 3 invokes a structured LLM DAG planner", "Reciprocal Rank Fusion (RRF, k=60)"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="fin_rev_and_guidance",
        filename="q4_financial_report_2025.pdf",
        question="Compare Q4 FY2025 revenue to Q1 FY2025 revenue and state management's Q1 FY2026 revenue guidance.",
        ground_truth_answer="Revenue grew from $118.4M in Q1 FY2025 to $148.6M in Q4 FY2025, and management guides Q1 FY2026 revenue to $152M-$155M.",
        expected_keywords=["$118.4M", "$148.6M", "$152M-$155M"],
        relevant_substrings=["Q1 FY2025 recognized revenue reached $118.4M", "$152M-$155M"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="soc2_worm_and_rpo",
        filename="soc2_audit_controls_2026.pdf",
        question="How are production schema changes logged under CC8.1 and what RPO/RTO targets apply under A1.2?",
        ground_truth_answer="CC8.1 streams append-only audit events to S3 Object Lock WORM storage with 365-day retention after dual maintainer approval, and A1.2 requires RTO <= 20 minutes and RPO <= 5 minutes.",
        expected_keywords=["365-day", "20 minutes", "5 minutes"],
        relevant_substrings=["365-day retention", "RTO) <= 20 minutes and Recovery Point Objective (RPO) <= 5 minutes"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="ct902_exclusions_and_coldchain",
        filename="clinical_trial_protocol_ct902.pdf",
        question="What renal exclusion cutoff applies in CT-902 and at what temperature must serum aliquots be stored?",
        ground_truth_answer="Patients with eGFR below 30 mL/min/1.73m2 are excluded, and serum aliquots must be stored at -80C +/- 5C.",
        expected_keywords=["30", "-80C"],
        relevant_substrings=["eGFR below 30", "-80C +/- 5C"],
        category="multi_hop",
    ),
    EvalSample(
        sample_id="ip_device_and_survival",
        filename="ip_and_separation_policy.pdf",
        question="Within how many minutes is IAM revoked upon termination and how long do general commercial vs trade-secret confidentiality duties survive?",
        ground_truth_answer="IAM deprovisioning revokes access within 15 minutes of HRIS termination; trade-secret obligations survive indefinitely whereas commercial confidentiality survives 5 years.",
        expected_keywords=["15 minutes", "indefinitely", "5-year"],
        relevant_substrings=["within 15 minutes", "survive indefinitely", "5-year post-separation"],
        category="multi_hop",
    ),

    # --- 4. Near-Miss Temporal & Tier Distractors ---
    EvalSample(
        sample_id="distractor_sla_tier2_vs_tier1",
        filename="vendor_sla_2026.pdf",
        question="What uptime SLA target applies specifically to Tier-2 sandbox clusters and does it provide credits?",
        ground_truth_answer="Tier-2 sandbox clusters have a 99.0% uptime target and carry no monetary service credits.",
        expected_keywords=["99.0%", "no monetary credits", "Tier-2"],
        relevant_substrings=["Tier-2 sandbox clusters, uptime target is 99.0% with no monetary credits"],
        category="near_miss_distractor",
    ),
    EvalSample(
        sample_id="distractor_sla_legacy_sku",
        filename="vendor_sla_2026.pdf",
        question="What was the retired 2024 API ingestion overage rate vs the active 2026 rate?",
        ground_truth_answer="Legacy 2024 SKU-INGEST-201 was $0.015/page (retired Jan 1, 2026), while active 2026 SKU-INGEST-409 is $0.008/page.",
        expected_keywords=["$0.015", "$0.008", "SKU-INGEST-201", "SKU-INGEST-409"],
        relevant_substrings=["SKU-INGEST-201", "SKU-INGEST-409"],
        category="near_miss_distractor",
    ),
    EvalSample(
        sample_id="distractor_gst_sez_unit_vs_dev",
        filename="gst_invoice_circular.pdf",
        question="Are SEZ Units exempt from mandatory e-invoice IRN generation compared to SEZ developers?",
        ground_truth_answer="Yes, SEZ Units are exempt from mandatory IRN generation, whereas SEZ developers remain subject to it on outward taxable supplies.",
        expected_keywords=["SEZ Units", "exempt", "SEZ developers"],
        relevant_substrings=["SEZ developers remain subject to IRN generation", "SEZ Units are exempt"],
        category="near_miss_distractor",
    ),
    EvalSample(
        sample_id="distractor_handbook_intern_pto",
        filename="employee_handbook.pdf",
        question="How many PTO days do interns and contractors accrue annually compared to full-time staff?",
        ground_truth_answer="Interns and part-time contractors accrue 12 pro-rated PTO days, whereas full-time staff receive 24 annual paid vacation days.",
        expected_keywords=["12", "24"],
        relevant_substrings=["24 days of paid vacation", "12 pro-rated PTO days"],
        category="near_miss_distractor",
    ),
    EvalSample(
        sample_id="distractor_fin_q2_q3_revenue",
        filename="q4_financial_report_2025.pdf",
        question="What were Nimbus Systems' Q2 FY2025 and Q3 FY2025 revenues specifically?",
        ground_truth_answer="Q2 FY2025 revenue was $126.9M and Q3 FY2025 revenue was $134.2M.",
        expected_keywords=["$126.9M", "$134.2M"],
        relevant_substrings=["Q2 FY2025 revenue climbed to $126.9M", "Q3 FY2025 revenue totaled $134.2M"],
        category="near_miss_distractor",
    ),
    EvalSample(
        sample_id="distractor_logistics_air_vs_ocean",
        filename="supply_chain_tariff_schedule.pdf",
        question="What is the express air cargo transit time, rate per kg, and minimum chargeable weight?",
        ground_truth_answer="Express air cargo delivers within 72 hours at $4.85/kg with a 45kg minimum consignment.",
        expected_keywords=["72 hours", "$4.85/kg", "45kg"],
        relevant_substrings=["72 hours at $4.85/kg", "45kg"],
        category="near_miss_distractor",
    ),

    # --- 5. Workspace-Wide Cross-Document Queries (filename=None) ---
    EvalSample(
        sample_id="crossdoc_fido2_policy_and_soc2",
        filename=None,
        question="Which security controls require FIDO2 hardware keys for production access across DualMind's workspace docs?",
        ground_truth_answer="Employee Handbook policy POL-SEC-804 requires FIDO2 hardware keys for production SSH/database access, and SOC 2 Control CC6.1 mandates WebAuthn/FIDO2 MFA on all privileged consoles.",
        expected_keywords=["FIDO2", "POL-SEC-804", "CC6.1"],
        relevant_substrings=["FIDO2", "POL-SEC-804"],
        category="cross_document",
    ),
    EvalSample(
        sample_id="crossdoc_embedding_and_oom",
        filename=None,
        question="Which embedding model and dimension are used for PDF chunks, and how much RAM must the embed worker pod have to avoid OOMKilled?",
        ground_truth_answer="PDF chunks are embedded using paraphrase-MiniLM-L3-v2 (384 dimensions), and RB-K8S-104 requires at least 2Gi memory per embed worker pod replica.",
        expected_keywords=["paraphrase-MiniLM-L3-v2", "384", "2Gi"],
        relevant_substrings=["paraphrase-MiniLM-L3-v2 (384 dimensions)", "2Gi per replica"],
        category="cross_document",
    ),
    EvalSample(
        sample_id="crossdoc_15min_slas",
        filename=None,
        question="Across engineering policies and vendor SLAs, which events require a 15-minute response or revocation window?",
        ground_truth_answer="ACME P1 outages require a 15-minute initial response, POL-SEC-804 requires reporting credential leaks within 15 minutes, SOC 2 CC6.1 OIDC workload tokens expire every 15 minutes, and offboarding revokes IAM access within 15 minutes.",
        expected_keywords=["15"],
        relevant_substrings=["15-minute", "15 minutes"],
        category="cross_document",
    ),
    EvalSample(
        sample_id="crossdoc_gst_credit_note_lookup",
        filename=None,
        question="What CBIC circular reference sets the November deadline for GST credit note declarations?",
        ground_truth_answer="Circular Ref CBIC-148-GST establishes the 30th November deadline following the financial year end.",
        expected_keywords=["CBIC-148-GST", "30th November"],
        relevant_substrings=["CBIC-148-GST"],
        category="cross_document",
    ),
    EvalSample(
        sample_id="crossdoc_gpu_tariff_hs_code",
        filename=None,
        question="What is the HS code and base duty for imported enterprise GPU server blades?",
        ground_truth_answer="Enterprise GPU server blades fall under HS Code 8471.50.0150 with a 0% MFN base duty under ITA-1.",
        expected_keywords=["8471.50.0150", "0%"],
        relevant_substrings=["8471.50.0150", "0% MFN base duty"],
        category="cross_document",
    ),

    # --- 6. Unanswerable Within Target Doc (Hallucination & Grounded Abstention Traps) ---
    EvalSample(
        sample_id="unans_sla_fedramp_certification",
        filename="vendor_sla_2026.pdf",
        question="Does the ACME 2026 Master Services Agreement specify FedRAMP High Authorization and GovCloud IL5 regions?",
        ground_truth_answer="Not covered in the document: the SLA specifies AES-256-GCM, eu-central-1 Frankfurt, and us-east-1 Virginia BAA clusters, with no mention of FedRAMP High or GovCloud IL5.",
        expected_keywords=[],
        relevant_substrings=[],
        category="unanswerable_in_doc",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="unans_gst_cryptocurrency_staking",
        filename="gst_invoice_circular.pdf",
        question="What GST TDS rate does the CBIC invoice circular prescribe for Ethereum staking rewards?",
        ground_truth_answer="Not covered in the document: the circular discusses invoice timelines, IRN thresholds, credit/debit notes, and QR codes, not Ethereum staking.",
        expected_keywords=[],
        relevant_substrings=[],
        category="unanswerable_in_doc",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="unans_ct902_pediatric_arm",
        filename="clinical_trial_protocol_ct902.pdf",
        question="What weight-adjusted CardioShield-XR dosage is approved for pediatric patients aged 6 to 11 in Protocol CT-902?",
        ground_truth_answer="Not covered in the document: CT-902 only enrolls adult patients aged 45-78.",
        expected_keywords=[],
        relevant_substrings=[],
        category="unanswerable_in_doc",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="unans_fin_q4_dividend_yield",
        filename="q4_financial_report_2025.pdf",
        question="What quarterly cash dividend per share did Nimbus Systems declare in Q4 FY2025?",
        ground_truth_answer="Not covered in the document: the financial supplement reports revenue, margins, NDR, FCF, and CapEx guidance, with no dividend declaration.",
        expected_keywords=[],
        relevant_substrings=[],
        category="unanswerable_in_doc",
        expect_pdf_hit=False,
    ),

    # --- 7. Out-of-Domain Stopword & Unrelated Traps ---
    EvalSample(
        sample_id="ood_stopword_trap_apple_ceo",
        filename="gst_invoice_circular.pdf",
        question="Who is the current CEO of Apple and what was its stock price yesterday?",
        ground_truth_answer="Out of domain: the GST circular does not contain information about Apple's CEO or stock price.",
        expected_keywords=[],
        relevant_substrings=[],
        category="out_of_domain",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="ood_stopword_trap_weather",
        filename="vendor_sla_2026.pdf",
        question="What is the weather forecast for Tokyo in the morning tomorrow?",
        ground_truth_answer="Out of domain: the vendor SLA does not contain Tokyo weather forecasts.",
        expected_keywords=[],
        relevant_substrings=[],
        category="out_of_domain",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="ood_handbook_world_cup",
        filename="employee_handbook.pdf",
        question="Who won the World Cup in the final match and what was the score?",
        ground_truth_answer="Out of domain: the engineering handbook does not contain World Cup sports results.",
        expected_keywords=[],
        relevant_substrings=[],
        category="out_of_domain",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="ood_k8s_sourdough_recipe",
        filename="kubernetes_runbook_prod.pdf",
        question="How many grams of starter levain should be folded into sourdough bread dough?",
        ground_truth_answer="Out of domain: the Kubernetes runbook does not contain baking recipes.",
        expected_keywords=[],
        relevant_substrings=[],
        category="out_of_domain",
        expect_pdf_hit=False,
    ),
    EvalSample(
        sample_id="ood_crossdoc_mars_rover",
        filename=None,
        question="What geological minerals did the Perseverance rover drill in Jezero Crater on Mars?",
        ground_truth_answer="Out of domain: none of the uploaded workspace documents cover Mars rover geology.",
        expected_keywords=[],
        relevant_substrings=[],
        category="out_of_domain",
        expect_pdf_hit=False,
    ),
]


def load_custom_dataset(
    dataset_path: Optional[str | Path] = None,
    docs_dir: Optional[str | Path] = None,
) -> Tuple[Dict[str, str], List[EvalSample]]:
    """Load custom evaluation documents (.txt, .md, .pdf) and JSON/JSONL samples, or default suite."""
    docs: Dict[str, str]
    if docs_dir:
        base = Path(docs_dir)
        if not base.is_dir():
            raise FileNotFoundError(f"docs_dir does not exist: {base}")
        docs = {}
        from app.vector_store import extract_pdf_text

        for file_path in sorted(base.iterdir()):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext in {".txt", ".md"}:
                content = file_path.read_text(encoding="utf-8", errors="replace").strip()
            elif ext == ".pdf":
                content = str((extract_pdf_text(str(file_path)) or {}).get("text", "")).strip()
            else:
                continue
            if content:
                docs[file_path.name] = content
        if not docs:
            raise ValueError(f"No readable .txt/.md/.pdf documents found in {base}")
    else:
        docs = dict(EVAL_DOCUMENTS)

    samples: List[EvalSample]
    if dataset_path:
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"dataset_path does not exist: {path}")
        raw_text = path.read_text(encoding="utf-8").strip()
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw_text)
            rows = parsed if isinstance(parsed, list) else parsed.get("samples", [])
            if isinstance(parsed, dict) and parsed.get("documents") and not docs_dir:
                docs = dict(parsed["documents"])

        samples = []
        for idx, row in enumerate(rows):
            fname = row.get("filename")
            if fname in ("", "*"):
                fname = None
            samples.append(
                EvalSample(
                    sample_id=str(row.get("sample_id") or f"custom_{idx + 1}"),
                    filename=fname,
                    question=str(row["question"]),
                    ground_truth_answer=str(row.get("ground_truth_answer") or row.get("ground_truth") or ""),
                    expected_keywords=list(row.get("expected_keywords") or []),
                    relevant_substrings=list(row.get("relevant_substrings") or []),
                    category=str(row.get("category") or "factual_rag"),
                    expect_pdf_hit=bool(row.get("expect_pdf_hit", True)),
                )
            )
    else:
        samples = list(EVAL_SAMPLES)

    return docs, samples


def filter_samples(
    samples: Sequence[EvalSample],
    *,
    categories: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[EvalSample]:
    """Filter samples by category list and optionally draw a deterministic subset."""
    filtered = list(samples)
    if categories:
        allowed = {c.strip().lower() for c in categories if c.strip()}
        filtered = [s for s in filtered if s.category.lower() in allowed]
    if max_samples is not None and max_samples > 0 and len(filtered) > max_samples:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(filtered)), max_samples))
        filtered = [filtered[i] for i in indices]
    return filtered
