<div align="center">

<img src="assets/dualmind_logo.png" alt="DualMind Logo" width="160" />

# DualMind

**Agentic Hybrid GraphRAG Assistant — Bi-Temporal Memory — 5-Dimensional 4-Tier & DAG Routing**

An enterprise-ready conversational AI that unifies multi-format document intelligence (PyMuPDF + dedicated Gemini OCR), Neo4j GraphRAG, and multi-engine web research (Tavily + Exa),<br/>
powered by a 5-dimensional 4-tier agentic router, UI-triggered Ultra Deep Research, parallel large-PDF synthesis, a bi-temporal user memory engine, 4-layer SHA-256 caching, quota-aware Gemini + Groq orchestration, and live SSE streaming.

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gemini](assets/badge_gemini.svg)](https://ai.google.dev)
[![Groq](assets/badge_groq.svg)](https://groq.com)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL%20%2B%20pgvector-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![Neo4j](https://img.shields.io/badge/Neo4j-GraphRAG%20%2B%20Memory-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com)
[![Cohere](https://img.shields.io/badge/Cohere-Rerank%20v3.5-FF4D00?style=for-the-badge&logo=cohere&logoColor=white)](https://cohere.com)
[![Tavily](https://img.shields.io/badge/Tavily-Web%20Search-00B4D8?style=for-the-badge&logo=tavily&logoColor=white)](https://tavily.com)
[![Exa](https://img.shields.io/badge/Exa-Neural%20Search-1F2937?style=for-the-badge)](https://exa.ai)
[![Hugging Face](https://img.shields.io/badge/Deploy-HF%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces)
[![Vercel](https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vercel.com)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-Automated-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![License](https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)

</div>

<br/>

---

<br/>

## <img src="assets/badges/sec_features.svg" alt="Features" height="22" />

<table>
<tr>
<td width="50%" valign="top">

<img src="assets/badges/feat_router.svg" alt="4-Tier Agentic Router & DAG" height="18" /><br/>
5-dimensional intent classification across Stage 0 safety/fast-path → Stage 1 semantic & comparison prototypes (`BAAI/bge-small-en-v1.5`) → Stage 2 12-head Multi-LoRA ModernBERT → Stage 3 DAG planner

<br/>

<img src="assets/badges/feat_docs.svg" alt="Multi-Format Docs + Dedicated Gemini OCR" height="18" /><br/>
Extracts digital PDFs, DOCX, PPTX, XLSX, CSV, HTML, RTF, EPUB, and routes scanned PDFs/images exclusively via an isolated `GEMINI_OCR_API_KEY` pipeline with explicit error reporting

<br/>

<img src="assets/badges/feat_rag.svg" alt="Hybrid RAG + Lazy GraphRAG" height="18" /><br/>
Combines `pgvector` HNSW semantic search, BM25 keyword retrieval, Neo4j 2-hop lazy GraphRAG + evolving ontology, Cohere `rerank-v3.5`, strict per-chat PDF isolation, parallel large-PDF synthesis, and UI-triggered multi-engine **Ultra Deep Research** (Tavily + Exa)

<br/>

<img src="assets/badges/feat_sse.svg" alt="Backend-Driven SSE Status & Citations" height="18" /><br/>
Emits truthful pipeline `status` stage events mapped to UI progress cycles, inline clickable domain pills, and a scrollable source inspection popup

</td>
<td width="50%" valign="top">

<img src="assets/badges/feat_memory.svg" alt="Bi-Temporal Memory & 4-Zone Context" height="18" /><br/>
Always-on Memory Diary, Zone A–D cache-safe prefix packing, epoch compaction, provenance-gated fact extraction, and Neo4j + `pgvector` user fact graphs

<br/>

<img src="assets/badges/feat_models.svg" alt="Quota-Aware Gemini + Groq Adapter" height="18" /><br/>
Preemptive bucketed model fallback, per-model cooldown tracking, native Gemini SSE streaming, and dedicated Groq adapter (`groq_service`) for fast background chat titling

<br/>

<img src="assets/badges/feat_library.svg" alt="Workspace Library & Report Artifacts" height="18" /><br/>
Chat-triggered multi-page **PDF**, **DOCX**, and structured **CSV** artifact exports saved in Library › `Artifacts` alongside uploaded `Your files`, plus composer **`+`** tools, Dark & Light themes, and strict per-chat document isolation

<br/>

<img src="assets/badges/feat_security.svg" alt="Enterprise Auth, RLS & Security" height="18" /><br/>
Seamless Google OIDC sign-in (allowlisted DB users), Email OTP, rotating refresh tokens, PostgreSQL forced RLS (`tenant_id`), incognito mode, and GDPR erasure

</td>
</tr>
</table>

<br/>

---

<br/>

## <img src="assets/badges/sec_router.svg" alt="How the 4-Tier Router & Context Engine Work" height="22" />

DualMind routes every query through a cascading **4-tier, 5-dimensional pipeline** (`RoutingDimensions`) while `ModelService` handles quota-aware pre-emptive Gemini model selection dynamically per logical tier:

| Stage / Component | Purpose | Typical Latency |
|---|---|---|
| **Stage 0 — Fast Gate & WAF** | Prompt-injection guard, slash commands, greeting/meta/ATS bypass, attachment routing & baseline 5D state | `< 2 ms` |
| **Stage 1 — Semantic Router** | Calibrated `ROUTE_UTTERANCES` + `SEMANTIC_COMPARISON_UTTERANCES` (blueprint vs live-web vs doc comparisons) | `~10–40 ms` |
| **Stage 2 — 12-Head Multi-LoRA Classifier** | Shared ModernBERT backbone predicting 7 intents, tier, freshness, scope, safety + all 5 dimensions (`goal`, `source`, `grounding`, `reasoning`, `ambiguity`, `persona`, `style`) | `< 5 ms` surrogate / CPU ONNX |
| **Stage 3 — DAG Planner** | Coreference resolution, clarification gate, 5D refinement & parallel multi-step DAG decomposition | `On escalation` |

### 5-Dimensional Multi-Select Intent Space

Each of the 5 dimensions supports **multi-select** (`>= 1` values per dimension, e.g. combining `structured_blueprint` + `comparison_table` + `interactive_artifact` or `parametric_primary` + `live_web`), while preserving early-exit whenever all 5 dimension slots are populated with high confidence.

| Dimension | Possible States |
|---|---|
| **1. Cognitive Goal (`>= 1`)** | `casual_social`, `fact_lookup`, `learn_concept`, `design_architecture`, `implement_guidance`, `implement_code`, `debug_troubleshoot`, `compare_evaluate`, `summarize_distill`, `synthesize_research`, `analyze_data`, `execute_action`, `creative_draft`, `recall_memory` |
| **2. Knowledge Source & Grounding (`>= 1`)** | Sources: `parametric_primary`, `internal_rag`, `workspace_memory`, `live_web`, `hybrid_web_internal`, `hybrid_web_parametric` · Grounding: `parametric_only`, `web_optional_verify`, `enrichment_blend`, `strict_grounding`, `memory_grounded` |
| **3. Reasoning & Ambiguity (`>= 1`)** | Reasoning: `fast_direct`, `structured_synthesis`, `deep_reasoning`, `parallel_map_reduce` · Ambiguity: `answer_directly`, `state_assumptions_and_answer`, `clarify_first`, `scope_then_deepen` |
| **4. Persona Posture (`>= 1`)** | `warm_companion`, `direct_concise`, `senior_architect_mentor`, `peer_engineer`, `socratic_tutor`, `research_analyst`, `executive_brief`, `creative_partner` |
| **5. Output Style & Export (`>= 1`)** | `short_direct`, `conversational_prose`, `structured_blueprint`, `comparison_table`, `runnable_code`, `executive_brief`, `study_guide_notes`, `evidence_cited_report`, `interactive_artifact` (`PDF` / `DOCX` / `CSV`) |

### Canonical Intent Classes

```
 direct         Greetings, general Q&A, teacher-mode explanations, memory recall, or diary updates
 creative_chat  Brainstorming, ideation, and long-form creative writing
 local_rag      Factual lookup, full-document summarization/notes, or ATS resume critique
 graph_rag      Multi-hop cross-document synthesis & entity comparisons via Neo4j GraphRAG
 web_search     Fresh real-time web lookup via Tavily
 code_agent     Code generation, debugging, SQL, and structured data analysis
 deep_research  Multi-step parallel synthesis combining documents, GraphRAG, and live web sources
```

### 3-Tier Web & Research Retrieval Depth

| Mode | Trigger | Execution & Caps |
|---|---|---|
| **Normal Web Search** | Auto-routed by Stage 1/2 | `1` Tavily query (`top_k=5` → local ranker `4` → prompt `4` / UI `6`) |
| **Deep Research** | Heavy research cues or `/research` | Tavily `advanced` (`top_k=8` → ranker `7` → prompt `7`) + Doc/GraphRAG `top_k=12` / Cohere `12` (`UI 8`) |
| **Ultra Deep Research** | Strictly composer **`+ → Deep Research`** UI toggle | Up to `n=3` parallel feed lanes (`official_specs` Tavily `general`, `research_neural` **Exa REST**, `news_discourse` Tavily `news`, `top_k=6` each) + optional session PDFs + canonical dedupe + `max_per_domain=2` + Tavily `/extract` + Cohere Rerank → Prompt `12` web + `12` doc (`UI 10`) |

### Routing & Execution Flow

```mermaid
flowchart LR
    Q["User Query"] --> S0["Stage 0<br/>Safety & Fast Gate"]
    S0 -->|"greeting / slash / block"| EXEC["Scope & Tier Decision"]
    S0 -->|"needs semantics"| S1["Stage 1<br/>Semantic Router"]
    S1 -->|"high confidence"| EXEC
    S1 -->|"ambiguous"| S2["Stage 2<br/>Multi-Head Classifier"]
    S2 -->|"simple route"| EXEC
    S2 -->|"compound / coref"| S3["Stage 3<br/>DAG Planner"]
    S3 --> EXEC

    EXEC -->|"status SSE event"| CACHE{"SHA-256 Cache<br/>Direct / Semantic"}
    CACHE -->|"hit"| SSE["Native Gemini SSE<br/>Streaming Response"]
    CACHE -->|"miss & none"| DIRECT["4-Zone Context / Fast Stream"]
    CACHE -->|"miss & dag"| DAG["Parallel DAG Executor<br/>Docs + GraphRAG + Web"]
    DAG -->|"status: reranking"| RERANK["Cohere Rerank v3.5<br/>+ U-Shaped Context"]
    DIRECT --> SSE
    RERANK --> SSE

    style Q fill:#1a1a1a,stroke:#f97316,color:#fff
    style S0 fill:#f97316,stroke:#dd6b20,color:#fff
    style S1 fill:#1a1a1a,stroke:#ed8936,color:#fff
    style S2 fill:#1a1a1a,stroke:#9f7aea,color:#fff
    style S3 fill:#1a1a1a,stroke:#4299e1,color:#fff
    style EXEC fill:#1a1a1a,stroke:#f97316,color:#fff
    style CACHE fill:#1a1a1a,stroke:#48bb78,color:#fff
    style DIRECT fill:#1a1a1a,stroke:#48bb78,color:#fff
    style DAG fill:#1a1a1a,stroke:#4299e1,color:#fff
    style RERANK fill:#1a1a1a,stroke:#00B4D8,color:#fff
    style SSE fill:#1a1a1a,stroke:#4285F4,color:#fff
```

> Memory-enabled turns pack prompts in strict prefix stability (**Zone A** immutable persona + sorted tool schemas → **Zone B** session-frozen Memory Diary → **Zone C** rolling summary + atomic verbatim branch → **Zone D** volatile timestamp, U-shaped evidence & query), followed by async post-turn embedding, compaction checks, provenance-gated fact extraction, and optional Groq chat titling.

<br/>

---

<br/>

## <img src="assets/badges/sec_arch.svg" alt="Architecture" height="22" />

```mermaid
flowchart TB
    subgraph CLIENT["CLIENT LAYER"]
        UI["Responsive Web & Mobile UI (Vercel)<br/>SSE Stream | Live Status Cycles | Library & Settings"]
    end

    subgraph API["API GATEWAY"]
        FAST["FastAPI + Uvicorn<br/>Auth | Chat SSE | Upload & OCR | Library | Memory | GDPR"]
        AUTH["Google OIDC + Email OTP + Rotating JWT + Workspace Isolation"]
    end

    subgraph CORE["CORE ORCHESTRATION & CACHING"]
        ROUTER["4-Tier Intent Router + DAG Executor"]
        CTX["4-Zone Context Assembler + Compactor"]
        CACHE["4-Layer SHA-256 Cache<br/>Direct | Semantic | Retrieval | Embedding"]
        MOD["ModelService (Quota-Aware Pools) + Groq Titling"]
    end

    subgraph RETRIEVAL["INGESTION, RETRIEVAL & MEMORY TOOLS"]
        INGEST["Multi-Format Parser + Isolated Gemini OCR"]
        SEMANTIC["pgvector Semantic + BM25 Search"]
        GRAPHRAG["Neo4j 2-Hop GraphRAG + Evolving Ontology"]
        MEMTOOLS["Memory Tools<br/>conversation_search | memory_search | diary"]
        WEB["Tavily + Exa Multi-Lane Search<br/>Web + Research + /extract"]
        RERANK["Cohere Rerank v3.5"]
    end

    subgraph DATA["DATA & GRAPH LAYER (MULTI-TENANT RLS)"]
        SUPABASE["Supabase PostgreSQL 16 + Alembic<br/>Users | Sessions | Refresh Tokens | Messages | Diary | Facts"]
        VECTOR["Supabase pgvector (HNSW)<br/>Document Chunks + Memory Embeddings"]
        NEO4J["Neo4j AuraDB<br/>Document Graph + Bi-Temporal User Graph"]
    end

    subgraph EXTERNAL["EXTERNAL AI SERVICES"]
        GEMINI["Google Gemini API (Chat Key + Isolated OCR Key)"]
        GROQ["Groq API (Optional Background Titling)"]
        TAVILY["Tavily Search + /extract API"]
        EXA["Exa Neural Search REST API"]
        COHERE["Cohere Rerank API"]
    end

    UI -->|"SSE Stream / REST"| FAST
    FAST --> AUTH
    FAST --> ROUTER & INGEST
    ROUTER --> CACHE & CTX & MOD
    ROUTER --> SEMANTIC & GRAPHRAG & WEB
    CTX --> MEMTOOLS
    SEMANTIC & WEB --> RERANK
    MEMTOOLS --> SUPABASE & NEO4J
    SEMANTIC --> VECTOR
    INGEST --> VECTOR & GEMINI
    GRAPHRAG --> NEO4J
    CTX & RERANK --> GEMINI
    MOD --> GROQ
    WEB --> TAVILY & EXA
    RERANK --> COHERE

    style CLIENT fill:#667eea,stroke:#5a67d8,stroke-width:2px,color:#fff
    style API fill:#48bb78,stroke:#38a169,stroke-width:2px,color:#fff
    style CORE fill:#ed8936,stroke:#dd6b20,stroke-width:2px,color:#fff
    style RETRIEVAL fill:#4299e1,stroke:#3182ce,stroke-width:2px,color:#fff
    style DATA fill:#9f7aea,stroke:#805ad5,stroke-width:2px,color:#fff
    style EXTERNAL fill:#fc8181,stroke:#f56565,stroke-width:2px,color:#fff
```

<br/>

---

<br/>

## <img src="assets/badges/sec_stack.svg" alt="Tech Stack" height="22" />

### Backend, Memory & AI

| Technology | Purpose |
|---|---|
| **FastAPI + Uvicorn** | Async API server, SSE streaming endpoints (`status`, `metadata`, `token`, `ats_card`, `done`), and background workers |
| **Google Gemini API** | Quota-aware SSE inference (`ModelService`) plus strictly isolated `GEMINI_OCR_API_KEY` document/image OCR |
| **Groq API (Optional)** | Dedicated lightweight adapter (`groq_service.py`) for fast chat title generation without consuming Gemini quota |
| **Supabase PostgreSQL 16 + `pgvector`** | Primary multi-tenant DB with forced RLS, Supavisor transaction context, FTS, and HNSW vector indexes |
| **SQLAlchemy 2 + Alembic + `psycopg`** | Declarative ORM models and automated schema migrations (`001_memory_engine`) |
| **Neo4j AuraDB** | Document knowledge graph (lazy 2-hop GraphRAG + evolving ontology) and bi-temporal user memory graph |
| **4-Layer SHA-256 Cache** | In-memory `DirectCache`, partitioned `SemanticCache`, `RetrievalCache`, and `EmbeddingCache` |
| **Cohere API (`rerank-v3.5`)** | Cross-encoder reranking over retrieved document & Ultra Deep passages |
| **Tavily API (`/search` + `/extract`)** | Real-time web & news search, domain filtering, full-page extraction, and automatic web fallback |
| **Exa REST API (`api.exa.ai`)** | Neural/auto technical & research paper search lane inside UI-triggered Ultra Deep Research |
| **PyMuPDF + `pypdf` + SentenceTransformers** | Multi-format document extraction (`PDF`, `DOCX`, `PPTX`, `XLSX`, `CSV`, etc.), local embeddings, and Stage 1 routing |
| **Google OIDC + JWT + bcrypt + Pydantic** | Pre-authorized Google sign-in verification, Email OTP, rotating refresh tokens, and strict validation |

### Frontend

| Technology | Purpose |
|---|---|
| **Responsive HTML5 / CSS3 / Vanilla JS** | Desktop & mobile workspace UI, SSE live-status wording mapper, inline citations, Library view, and Settings/Theme switcher |
| **Marked.js + DOMPurify + Highlight.js** | Sanitized markdown rendering and code syntax highlighting |
| **Plus Jakarta Sans + Inter + JetBrains Mono** | Modern UI & monospace typography |

### DevOps & Hosting

| Tool | Purpose |
|---|---|
| **Docker** | Backend containerization |
| **GitHub Actions** | Automated CI/CD — `pytest` suite, Docker Hub build, Render deploy, and HF Space sync |
| **Hugging Face Spaces** | Managed Python 3.11 backend hosting (mounted via [`app.py`](app.py)) |
| **Vercel** | Global edge hosting for [`frontend/`](frontend/) |

<br/>

---

<br/>

## <img src="assets/badges/sec_quickstart.svg" alt="Quick Start" height="22" />

### Prerequisites

- Python 3.11+ and Node.js (for JS syntax validation)
- Docker (optional, for containerized deployment)
- Service credentials: [Google Gemini](https://aistudio.google.com), [Supabase](https://supabase.com), [Neo4j AuraDB](https://neo4j.com/cloud/aura/), [Tavily](https://tavily.com), [Cohere](https://dashboard.cohere.com), and optional [Groq](https://console.groq.com) / Google OAuth Client ID

### 1. Clone the repository

```bash
git clone https://github.com/ajayraj30002/DualMind.git
cd DualMind
```

### 2. Configure environment variables

Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and fill in your credentials:

```env
# Main Chat LLM (Google Gemini)
GEMINI_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-2.5-flash
GEMINI_TIER_MODE=free

# Dedicated OCR Key (strictly isolated from GEMINI_API_KEY; required for scanned PDFs/images)
GEMINI_OCR_API_KEY=your_gemini_ocr_api_key
GEMINI_PDF_BATCH_PAGES=12

# Optional Fast Background Adapter (Chat Titling)
GROQ_API_KEY=your_groq_api_key

# Search & Reranking
TAVILY_API_KEY=your_tavily_api_key
EXA_API_KEY=your_exa_api_key
COHERE_API_KEY=your_cohere_api_key
COHERE_RERANK_MODEL=rerank-v3.5

# Supabase REST & PostgreSQL (Supavisor Pool + Direct Migration URL)
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key
SUPABASE_JWT_SECRET=your_supabase_jwt_secret
SUPABASE_DB_URL=postgresql://postgres.your-project-ref:password@aws-0-region.pooler.supabase.com:6543/postgres?sslmode=require
SUPABASE_MIGRATION_URL=postgresql://postgres.your-project-ref:password@aws-0-region.pooler.supabase.com:5432/postgres?sslmode=require

# Neo4j AuraDB (GraphRAG + Bi-Temporal Memory Graph)
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Auth, Google OIDC & Runtime Security
JWT_SECRET_KEY=your_jwt_secret_key
ALLOW_SELF_SIGNUP=false
GOOGLE_CLIENT_ID=your_google_oauth_client_id.apps.googleusercontent.com
ALLOWED_ORIGINS=http://localhost:3000,http://localhost:5500
```

### 3. Run database migrations (Alembic + Supabase)

Run the SQLAlchemy/Alembic migration to enable `pgvector`, create all composite-key memory tables (`conversations`, `messages`, `user_memory_diary`, `user_memory_facts`), HNSW/GIN indexes, and forced Row-Level Security policies:

```bash
cd backend
alembic upgrade head
```

### 4a. Run with Docker

```bash
cd backend
docker-compose up --build
```

### 4b. Run locally without Docker

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Run tests & serve frontend

```bash
# Validate frontend syntax
node --check frontend/script.js

# Backend unit & integration test suite
cd backend
python -m pytest tests/ -v

# Serve the frontend locally
cd ../frontend
python -m http.server 5500
```

<br/>

---

<br/>

## <img src="assets/badges/sec_structure.svg" alt="Project Structure" height="22" />

```
DualMind/
├── app.py                               # Hugging Face Spaces entrypoint mounting FastAPI
├── requirements.txt                     # Root dependencies for HF Space runtime
├── backend/
│   ├── alembic/
│   │   ├── env.py                       # Alembic environment (SUPABASE_MIGRATION_URL)
│   │   └── versions/
│   │       └── 001_memory_engine.py     # pgvector, composite tables, HNSW/GIN & forced RLS
│   ├── app/
│   │   ├── main.py                      # FastAPI endpoints (auth, SSE chat, files, library, memory, GDPR)
│   │   ├── config.py                    # Environment config (isolated Gemini chat/OCR keys, Groq, Supabase, Neo4j)
│   │   ├── auth.py                      # Google OIDC verification, JWT creation/rotation & OTP auth
│   │   ├── cache.py                     # 4-layer SHA-256 Direct/Semantic/Retrieval/Embedding caches
│   │   ├── vector_store.py              # Multi-format parsing, isolated Gemini OCR, embeddings & pgvector search
│   │   ├── models/
│   │   │   └── schemas.py               # Pydantic request/response schemas
│   │   ├── memory/
│   │   │   ├── context_assembler.py     # 4-zone prompt packer & epoch auto-compactor
│   │   │   ├── db.py                    # Supavisor transaction-local RLS & HNSW helper
│   │   │   ├── embeddings.py            # Memory embeddings & token counting
│   │   │   ├── models.py                # SQLAlchemy ORM schema for memory tables
│   │   │   ├── neo4j_memory.py          # Bi-temporal user knowledge graph (soft invalidation)
│   │   │   ├── post_turn.py             # Async embed, compaction & anti-poisoning fact extractor
│   │   │   ├── schemas.py               # Memory domain models
│   │   │   ├── store.py                 # PostgresMemoryStore + InMemoryMemoryStore
│   │   │   └── tools.py                 # Server-side tenant-scoped agent memory tools
│   │   ├── rag/
│   │   │   ├── closed_domain.py         # Document retrieval interface
│   │   │   ├── dag_executor.py          # Concurrent DAG step execution engine (normal + Deep Research scaling)
│   │   │   ├── exa_domain.py            # Exa REST neural search adapter for Ultra Deep Research
│   │   │   ├── graph_rag.py             # Lazy 2-hop Neo4j GraphRAG entity bridging
│   │   │   ├── hybrid.py                # Core hybrid stream, SSE status emitter, Gemini client & memory loop
│   │   │   ├── neo4j_graph.py           # Neo4j document graph ingestion & query driver
│   │   │   ├── ontology.py              # Evolving ontology & alias resolution
│   │   │   ├── ontology_extractor.py    # Structured triple extraction for GraphRAG
│   │   │   ├── open_domain.py           # Tavily search + /extract web interface
│   │   │   ├── prompts.py               # Intent-adaptive 5D system & RAG prompt builders
│   │   │   ├── response_formatter.py    # Grounded formatting & inline source citation handling
│   │   │   └── ultra_deep_research.py   # UI-triggered n<=3 multi-lane Ultra Deep Research orchestrator
│   │   ├── routing/
│   │   │   ├── pipeline.py              # 4-tier, 5-dimensional routing orchestrator
│   │   │   ├── stage0_gate.py           # Deterministic safety, slash, modality & 5D fast gate
│   │   │   ├── stage1_semantic.py       # Calibrated route + comparison-prototype semantic router
│   │   │   ├── stage2_modernbert.py     # 12-head Multi-LoRA ModernBERT & 5D surrogate classifier
│   │   │   ├── stage3_planner.py        # Small-LLM query rewriter, 5D refiner & DAG planner
│   │   │   ├── taxonomy.py              # Canonical intents, 5D RoutingDimensions, scopes & tiers
│   │   │   └── utterances.py            # Route utterances, comparison prototypes & calibration set
│   │   └── services/
│   │       ├── groq_service.py          # Quota-isolated Groq adapter for chat titling
│   │       ├── library_service.py       # Library manager & PDF/DOCX/CSV renderer (tables + footers)
│   │       └── model_service.py         # Quota-aware Gemini catalog discovery & pre-emptive fallback
│   ├── scripts/
│   │   └── train_stage2_modernbert.py   # 12-head Multi-LoRA ModernBERT training & ONNX export script
│   ├── tests/
│   │   ├── test_caches.py
│   │   ├── test_dag_and_graphrag.py
│   │   ├── test_eval_pipeline.py
│   │   ├── test_evolving_ontology.py
│   │   ├── test_hybrid_integration.py
│   │   ├── test_library.py
│   │   ├── test_local_pdf_ocr.py
│   │   ├── test_memory_engine.py
│   │   ├── test_pdf_ocr_fallback.py
│   │   ├── test_routing_pipeline.py
│   │   ├── test_security_hardening.py
│   │   ├── test_session_persistence.py
│   │   └── test_ultra_deep_research.py
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── index.html                       # Enterprise workspace UI shell
│   ├── script.js                        # SSE live-status mapper, OIDC login, Library, Settings & chat logic
│   ├── styles.css                       # Responsive Dark & Light workspace design system
│   ├── orb.js                           # Interactive 3D orb renderer
│   └── vercel.json                      # Vercel SPA/static routing config
├── .github/
│   └── workflows/
│       └── deploy.yaml                  # CI/CD — pytest → Docker Hub → Render & HF Spaces
└── assets/
    ├── badges/                          # Local flat-square section & feature SVG badges
    ├── badge_gemini.svg
    ├── badge_groq.svg
    ├── dualmind_brain_tight.png
    └── dualmind_logo.png
```

<br/>

---

<br/>

## <img src="assets/badges/sec_cicd.svg" alt="CI/CD Pipeline" height="22" />

```mermaid
flowchart LR
    A["Push to main"] --> B["Run Tests<br/>py_compile + pytest"]
    B --> C["Build Docker Image"]
    C --> D["Push to Docker Hub"]
    D --> E["Deploy Backend<br/>Render"]
    A --> HF["Deploy Backend<br/>Hugging Face Spaces"]
    A --> F["Deploy Frontend<br/>Vercel"]

    style A fill:#1a1a1a,stroke:#f97316,color:#fff
    style B fill:#1a1a1a,stroke:#48bb78,color:#fff
    style C fill:#1a1a1a,stroke:#2496ED,color:#fff
    style D fill:#1a1a1a,stroke:#2496ED,color:#fff
    style E fill:#1a1a1a,stroke:#46E3B7,color:#fff
    style HF fill:#1a1a1a,stroke:#FFD21E,color:#fff
    style F fill:#1a1a1a,stroke:#000,color:#fff
```

| Job | Trigger | What it does |
|---|---|---|
| **Test** | Every push & PR | Runs `py_compile` and `pytest tests/ -v --cov=app` |
| **Build & Push** | Push to `main` | Builds backend Docker image and pushes to Docker Hub |
| **Deploy Render** | After build | Triggers Render deployment and verifies `/health` |
| **Deploy HF Space** | Push to `main` | Syncs `backend/`, `app.py`, `requirements.txt` & `README.md` to Hugging Face Spaces |
| **Deploy Frontend** | Push to `main` | Automatic Vercel deployment |

<br/>

---

<br/>

## <img src="assets/badges/sec_license.svg" alt="License" height="22" />

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

<br/>

---

<div align="center">

<img src="assets/dualmind_logo.png" width="40" />

**Built with intent-driven intelligence**

</div>
