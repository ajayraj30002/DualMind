---
title: DualMind
emoji: ??
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
python_version: 3.11
app_file: app.py
pinned: false
license: mit
---

<div align="center">

<img src="assets/dualmind_logo.png" alt="DualMind Logo" width="160" />  

# DualMind 
 
**Agentic Hybrid GraphRAG Assistant ? Bi-Temporal Memory ? 4-Tier Intent & DAG Routing**

An enterprise-ready conversational AI that unifies PDF vector/keyword search, Neo4j GraphRAG, and real-time web intelligence,<br/>
powered by a 4-tier agentic router, a bi-temporal user memory engine, 4-layer SHA-256 caching, and native Google Gemini SSE streaming.

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash%20%2F%20Pro-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL%20%2B%20pgvector-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![Neo4j](https://img.shields.io/badge/Neo4j-GraphRAG%20%2B%20Memory-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com)
[![Cohere](https://img.shields.io/badge/Cohere-Rerank%20v3.5-FF4D00?style=for-the-badge&logo=cohere&logoColor=white)](https://cohere.com)
[![Tavily](https://img.shields.io/badge/Tavily-Web%20Search-00B4D8?style=for-the-badge&logo=tavily&logoColor=white)](https://tavily.com)
[![Hugging Face](https://img.shields.io/badge/Deploy-HF%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces)
[![Vercel](https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vercel.com)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-Automated-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![License](https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)

</div>

<br/>

## ?? DualMind Demo

https://github.com/user-attachments/assets/9d080bfc-b7ff-47a1-b57a-bdd5bf26b63a

<br/>

---

<br/>

## <img src="https://img.shields.io/badge/?-Features-f97316?style=flat-square" height="22" />

<table>
<tr>
<td width="50%">

<img src="https://img.shields.io/badge/?-4--Tier_Agentic_Router_&_DAG-f97316?style=flat-square" height="18" /><br/>
Cascading Stage 0 security/fast-path gate ? Stage 1 semantic router ? Stage 2 classifier ? Stage 3 DAG planner across 7 canonical intents

<img src="https://img.shields.io/badge/?-Hybrid_PDF_RAG_+_GraphRAG-4299e1?style=flat-square" height="18" /><br/>
Combines `pgvector` semantic search, BM25 keyword retrieval, and Neo4j 2-hop lazy GraphRAG with evolving ontology extraction

<img src="https://img.shields.io/badge/?-Live_Web_+_Cohere_Rerank-00B4D8?style=flat-square" height="18" /><br/>
Parallel Tavily real-time web search and Cohere `rerank-v3.5` cross-encoder reranking with automatic hybrid web fallback

<img src="https://img.shields.io/badge/?-Bi--Temporal_Memory_Engine-ed8936?style=flat-square" height="18" /><br/>
Always-on Memory Diary, branching conversation trees, epoch auto-compaction, and Neo4j + `pgvector` bi-temporal user fact graphs

</td>
<td width="50%">

<img src="https://img.shields.io/badge/?-4--Zone_Cache--Safe_Context-9f7aea?style=flat-square" height="18" /><br/>
Strict Zone A?D prefix stability with atomic `tool_use`/`tool_result` preservation and provenance-gated anti-poisoning extraction

<img src="https://img.shields.io/badge/?-4--Layer_SHA--256_Caching-48bb78?style=flat-square" height="18" /><br/>
Deterministic `DirectCache`, partitioned `SemanticCache` (with numeric guards), `RetrievalCache`, and `EmbeddingCache`

<img src="https://img.shields.io/badge/?-Sub--Second_Gemini_SSE-4285F4?style=flat-square" height="18" /><br/>
Native Gemini `:streamGenerateContent` SSE with persistent HTTP pooling, `thinkingBudget` tuning, and parallel DB context prep

<img src="https://img.shields.io/badge/?-Multi--Tenant_RLS_&_Security-fc8181?style=flat-square" height="18" /><br/>
Composite `(tenant_id, ...)` keys, forced PostgreSQL RLS (`set_config` local), Neo4j tenant filters, incognito isolation, and GDPR erasure

</td>
</tr>
</table>

<br/>

---

<br/>

## <img src="https://img.shields.io/badge/?-How_the_4--Tier_Router_&_Context_Engine_Work-f97316?style=flat-square" height="22" />

DualMind routes every query through a cascading **4-tier intent & model-tier pipeline** (`Auto` selects `gemini-2.5-flash-lite`, `gemini-2.5-flash`, or `gemini-2.5-pro` automatically per query complexity):

| Stage / Component | Purpose | Typical Latency |
|---|---|---|
| **Stage 0 ? Fast Gate & WAF** | Prompt-injection guard, slash commands, greeting/meta bypass, modality checks | `< 2 ms` |
| **Stage 1 ? Semantic Router** | Calibrated embedding similarity (`BAAI/bge-small-en-v1.5`) with single-clause guard | `10?25 ms` |
| **Stage 2 ? Multi-Head Classifier** | Shared-base intent, retrieval scope, tier, freshness & safety scoring | `CPU / ONNX` |
| **Stage 3 ? DAG Planner** | Coreference resolution, clarification gate, and parallel multi-step DAG decomposition | `On escalation` |

### Canonical Intent Classes

```
 direct         Greetings, general Q&A, memory recall, or diary updates (scoped memory tools)
 creative_chat  Brainstorming, ideation, and long-form creative writing
 local_rag      Factual lookup, summarization, or ATS analysis over uploaded PDFs
 graph_rag      Multi-hop cross-document synthesis & entity comparisons via Neo4j GraphRAG
 web_search     Fresh real-time web lookup via Tavily
 code_agent     Code generation, debugging, SQL, and structured data analysis
 deep_research  Multi-step parallel synthesis combining PDFs, GraphRAG, and live web sources
```

### Routing & Execution Flow

```mermaid
flowchart LR
    Q["User Query"] --> S0["Stage 0<br/>Safety & Fast Gate"]
    S0 -->|"greeting / slash / block"| EXEC["Scope & Tier Decision"]
    S0 -->|"needs semantics"| S1["Stage 1<br/>Semantic Router"]
    S1 -->|"high confidence"| EXEC
    S1 -->|"ambiguous"| S2["Stage 2<br/>Multi-Head Classifier"]
    S2 -->|"simple route"| EXEC
    S2 -->|"compound / coref"| S3["Stage 3<br/>DAG Planner (Gemini)"]
    S3 --> EXEC

    EXEC --> CACHE{"SHA-256 Cache<br/>Direct / Semantic"}
    CACHE -->|"hit"| SSE["Native Gemini SSE<br/>Streaming Response"]
    CACHE -->|"miss & none"| DIRECT["4-Zone Context / Fast Stream"]
    CACHE -->|"miss & dag"| DAG["Parallel DAG Executor<br/>PDF + GraphRAG + Web"]
    DAG --> RERANK["Cohere Rerank v3.5<br/>+ U-Shaped Context"]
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

> Memory-enabled turns pack prompts in strict prefix stability (**Zone A** immutable persona + sorted tool schemas ? **Zone B** session-frozen Memory Diary ? **Zone C** rolling summary + atomic verbatim branch ? **Zone D** volatile timestamp, U-shaped evidence & query), followed by async post-turn embedding, compaction checks, and provenance-gated fact extraction.

<br/>

---

<br/>

## <img src="https://img.shields.io/badge/?-Architecture-f97316?style=flat-square" height="22" />

```mermaid
flowchart TB
    subgraph CLIENT["CLIENT LAYER"]
        UI["Frontend (Vercel)<br/>HTML/CSS/JS + SSE Stream + Memory Console"]
    end

    subgraph API["API GATEWAY"]
        FAST["FastAPI + Uvicorn<br/>Auth | Chat SSE | Documents | Memory | GDPR"]
        AUTH["JWT + bcrypt + Workspace Isolation"]
    end

    subgraph CORE["CORE ORCHESTRATION & CACHING"]
        ROUTER["4-Tier Intent Router + DAG Executor"]
        CTX["4-Zone Context Assembler + Compactor"]
        CACHE["4-Layer SHA-256 Cache<br/>Direct | Semantic | Retrieval | Embedding"]
        MOD["ModelService (Gemini 2.5 Auto / Pin)"]
    end

    subgraph RETRIEVAL["HYBRID RETRIEVAL & MEMORY TOOLS"]
        SEMANTIC["pgvector Semantic Search"]
        KEYWORD["BM25 + FTS Search"]
        GRAPHRAG["Neo4j 2-Hop GraphRAG + Ontology"]
        MEMTOOLS["Memory Tools<br/>conversation_search | memory_search | diary"]
        WEB["Tavily Web Search"]
        RERANK["Cohere Rerank v3.5"]
    end

    subgraph DATA["DATA & GRAPH LAYER (MULTI-TENANT RLS)"]
        SUPABASE["Supabase PostgreSQL 16 + Alembic<br/>Users | Sessions | Conversations | Messages | Diary | Facts"]
        VECTOR["Supabase pgvector (HNSW)<br/>Document Chunks + Memory Embeddings"]
        NEO4J["Neo4j AuraDB<br/>Document Graph + Bi-Temporal User Graph"]
    end

    subgraph EXTERNAL["EXTERNAL AI SERVICES"]
        GEMINI["Google Gemini API<br/>2.5 Flash / 2.5 Pro / 2.5 Flash-Lite"]
        TAVILY["Tavily Search API"]
        COHERE["Cohere Rerank API"]
    end

    UI -->|"SSE Stream / REST"| FAST
    FAST --> AUTH
    FAST --> ROUTER
    ROUTER --> CACHE
    ROUTER --> CTX
    ROUTER --> MOD
    ROUTER --> SEMANTIC & KEYWORD & GRAPHRAG & WEB
    CTX --> MEMTOOLS
    SEMANTIC & KEYWORD & WEB --> RERANK
    MEMTOOLS --> SUPABASE & NEO4J
    SEMANTIC & KEYWORD --> VECTOR
    GRAPHRAG --> NEO4J
    CTX & RERANK --> GEMINI
    WEB --> TAVILY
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

## <img src="https://img.shields.io/badge/?-Tech_Stack-f97316?style=flat-square" height="22" />

### Backend, Memory & AI

| Technology | Purpose |
|---|---|
| **FastAPI + Uvicorn** | Async web framework, SSE streaming endpoints, and background post-turn workers |
| **Google Gemini API** | Native Gemini SSE inference (`gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-2.5-flash-lite`) with `thinkingConfig` control |
| **Supabase PostgreSQL 16 + `pgvector`** | Primary multi-tenant DB with forced RLS, Supavisor transaction context, FTS, and HNSW vector indexes |
| **SQLAlchemy 2 + Alembic + `psycopg`** | Declarative ORM models and automated schema migrations (`001_memory_engine`) |
| **Neo4j AuraDB** | Document knowledge graph (lazy 2-hop GraphRAG + evolving ontology) and bi-temporal user memory graph |
| **4-Layer SHA-256 Cache** | In-memory `DirectCache`, partitioned `SemanticCache`, `RetrievalCache`, and `EmbeddingCache` |
| **Cohere API (`rerank-v3.5`)** | Cross-encoder reranking across PDF and web sources |
| **Tavily API** | Real-time web search and deep research fallback |
| **SentenceTransformers / FastEmbed** | Local embeddings and Stage 1 semantic routing |
| **PyPDF + JWT + bcrypt + Pydantic** | PDF ingestion, token auth, password hashing, and strict schema validation |

### Frontend

| Technology | Purpose |
|---|---|
| **HTML5 / CSS3 / Vanilla JS** | Enterprise workspace UI, SSE streaming renderer, Memory Diary & Cache Telemetry modal |
| **Marked.js + DOMPurify + Highlight.js** | Sanitized markdown rendering and code syntax highlighting |
| **Plus Jakarta Sans + Inter + JetBrains Mono** | Modern UI & monospace typography |

### DevOps & Hosting

| Tool | Purpose |
|---|---|
| **Docker** | Backend containerization |
| **GitHub Actions** | Automated CI/CD ? `pytest` suite, Docker Hub build, Render deploy, and HF Space sync |
| **Hugging Face Spaces** | Managed Python 3.11 backend hosting (mounted via [`app.py`](app.py)) |
| **Vercel** | Global edge hosting for [`frontend/`](frontend/) |

<br/>

---

<br/>

## <img src="https://img.shields.io/badge/?-Quick_Start-f97316?style=flat-square" height="22" />

### Prerequisites

- Python 3.11+ and Node.js (optional for JS syntax checks)
- Docker (optional, for containerized deployment)
- Service credentials: [Google Gemini](https://aistudio.google.com), [Supabase](https://supabase.com), [Neo4j AuraDB](https://neo4j.com/cloud/aura/), [Tavily](https://tavily.com), [Cohere](https://dashboard.cohere.com)

### 1. Clone the repository

```bash
git clone https://github.com/ajayraj30002/DualMind.git
cd DualMind
```

### 2. Configure environment variables

Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and fill in your credentials:

```env
# LLM (Google Gemini)
GEMINI_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-2.5-flash

# Search & Reranking
TAVILY_API_KEY=your_tavily_api_key
COHERE_API_KEY=your_cohere_api_key
COHERE_RERANK_MODEL=rerank-v3.5

# Supabase REST & PostgreSQL (Supavisor Pool + Direct Migration URL)
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key
SUPABASE_JWT_SECRET=your_supabase_jwt_secret
SUPABASE_DB_URL=postgresql+psycopg://postgres.your-project-ref:password@aws-0-region.pooler.supabase.com:6543/postgres
SUPABASE_MIGRATION_URL=postgresql+psycopg://postgres:password@db.your-project-ref.supabase.co:5432/postgres

# Neo4j AuraDB (GraphRAG + Bi-Temporal Memory Graph)
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Auth & Runtime Security
JWT_SECRET_KEY=your_jwt_secret_key
ALLOW_SELF_SIGNUP=false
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

## <img src="https://img.shields.io/badge/?-Project_Structure-f97316?style=flat-square" height="22" />

```
DualMind/
??? app.py                               # Hugging Face Spaces entrypoint mounting FastAPI
??? requirements.txt                     # Root dependencies for HF Space runtime
??? backend/
?   ??? alembic/
?   ?   ??? env.py                       # Alembic environment (SUPABASE_MIGRATION_URL)
?   ?   ??? versions/
?   ?       ??? 001_memory_engine.py     # pgvector, composite tables, HNSW/GIN & forced RLS
?   ??? app/
?   ?   ??? main.py                      # FastAPI endpoints (auth, SSE chat, files, memory, GDPR)
?   ?   ??? config.py                    # Environment configuration (Gemini, Supabase, Neo4j, cache)
?   ?   ??? auth.py                      # JWT token creation & verification
?   ?   ??? cache.py                     # 4-layer SHA-256 Direct/Semantic/Retrieval/Embedding caches
?   ?   ??? vector_store.py              # PDF parsing, local embeddings, BM25 & pgvector search
?   ?   ??? models/
?   ?   ?   ??? schemas.py               # Pydantic request/response schemas
?   ?   ??? memory/
?   ?   ?   ??? context_assembler.py     # 4-zone prompt packer & epoch auto-compactor
?   ?   ?   ??? db.py                    # Supavisor transaction-local RLS & HNSW helper
?   ?   ?   ??? embeddings.py            # Memory embeddings & token counting
?   ?   ?   ??? models.py                # SQLAlchemy ORM schema for memory tables
?   ?   ?   ??? neo4j_memory.py          # Bi-temporal user knowledge graph (soft invalidation)
?   ?   ?   ??? post_turn.py             # Async embed, compaction & anti-poisoning fact extractor
?   ?   ?   ??? schemas.py               # Memory domain models
?   ?   ?   ??? store.py                 # PostgresMemoryStore + InMemoryMemoryStore
?   ?   ?   ??? tools.py                 # Server-side tenant-scoped agent memory tools
?   ?   ??? rag/
?   ?   ?   ??? closed_domain.py         # PDF document retrieval interface
?   ?   ?   ??? dag_executor.py          # Concurrent DAG step execution engine
?   ?   ?   ??? graph_rag.py             # Lazy 2-hop Neo4j GraphRAG entity bridging
?   ?   ?   ??? hybrid.py                # Core hybrid stream, Gemini SSE client & memory tool loop
?   ?   ?   ??? neo4j_graph.py           # Neo4j document graph ingestion & query driver
?   ?   ?   ??? ontology.py              # Evolving ontology & alias resolution
?   ?   ?   ??? ontology_extractor.py    # Structured triple extraction for GraphRAG
?   ?   ?   ??? open_domain.py           # Tavily live web search interface
?   ?   ?   ??? response_formatter.py    # Grounded formatting & citation handling
?   ?   ??? routing/
?   ?   ?   ??? pipeline.py              # 4-tier routing orchestrator
?   ?   ?   ??? stage0_gate.py           # Deterministic safety, slash & fast-path gate
?   ?   ?   ??? stage1_semantic.py       # Calibrated embedding router
?   ?   ?   ??? stage2_modernbert.py     # Multi-head classifier
?   ?   ?   ??? stage3_planner.py        # Small-LLM query rewriter & DAG planner
?   ?   ?   ??? taxonomy.py              # Canonical intents, retrieval scopes & model tiers
?   ?   ?   ??? utterances.py            # Stage 1 semantic route utterances
?   ?   ??? services/
?   ?       ??? model_service.py         # Curated Gemini 2.5 discovery & tier resolution
?   ??? tests/
?   ?   ??? test_caches.py
?   ?   ??? test_dag_and_graphrag.py
?   ?   ??? test_evolving_ontology.py
?   ?   ??? test_hybrid_integration.py
?   ?   ??? test_memory_engine.py
?   ?   ??? test_routing_pipeline.py
?   ??? Dockerfile
?   ??? docker-compose.yaml
?   ??? .env.example
?   ??? requirements.txt
??? frontend/
?   ??? index.html                       # Enterprise workspace UI shell
?   ??? script.js                        # SSE streaming, dynamic model picker & memory console
?   ??? styles.css                       # Dark workspace design system
?   ??? orb.js                           # Interactive 3D orb renderer
??? .github/
?   ??? workflows/
?       ??? deploy.yaml                  # CI/CD ? pytest ? Docker Hub ? Render & HF Spaces
??? assets/
    ??? dualmind_logo.png
```

<br/>

---

<br/>

## <img src="https://img.shields.io/badge/?-CI/CD_Pipeline-f97316?style=flat-square" height="22" />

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

## <img src="https://img.shields.io/badge/?-License-f97316?style=flat-square" height="22" />

This project is licensed under the MIT License ? see the [LICENSE](LICENSE) file for details.

<br/>

---

<div align="center">

<img src="assets/dualmind_logo.png" width="40" />

**Built with intent-driven intelligence**

</div>
