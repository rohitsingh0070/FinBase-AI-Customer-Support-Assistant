# FinBase AI Customer Support Assistant

An **AI-powered FinTech Customer Support Assistant** built with **Retrieval-Augmented Generation (RAG)**, **FastAPI**, **ChromaDB**, **Google Gemini API (`google-genai`)**, **Neon PostgreSQL**, and **React (Vite)**.

Designed for the **ARTH – Python Full Stack Developer Assignment**, the assistant answers customer queries strictly from six official FinBase financial knowledge-base PDFs, shows verified source citations with confidence badges, safely abstains on unsupported questions, and runs comfortably within **Render Free (512 MB RAM)** by using **Gemini Embeddings API** instead of local PyTorch / Sentence Transformers.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Project Overview](#2-project-overview)
3. [Key Features](#3-key-features)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture](#5-system-architecture)
6. [RAG Pipeline Explanation](#6-rag-pipeline-explanation)
7. [Dataset Description](#7-dataset-description)
8. [Document Preprocessing & Chunking](#8-document-preprocessing--chunking)
9. [Embedding Model (Gemini API)](#9-embedding-model-gemini-api)
10. [Vector Database (ChromaDB)](#10-vector-database-chromadb)
11. [Retrieval Strategy (Hybrid Search)](#11-retrieval-strategy-hybrid-search)
12. [LLM & Grounded Prompt Strategy](#12-llm--grounded-prompt-strategy)
13. [API Documentation](#13-api-documentation)
14. [Installation & Setup](#14-installation--setup)
15. [Environment Variables](#15-environment-variables)
16. [Running Locally](#16-running-locally)
17. [Testing & Evaluation Results](#17-testing--evaluation-results)
18. [Deployment Guide (Render Free + Vercel/Netlify)](#18-deployment-guide-render-free--vercelnetlify)
19. [Limitations](#19-limitations)
20. [Future Improvements](#20-future-improvements)

---

## 1. Problem Statement

General-purpose chatbots frequently hallucinate financial policies, interest rates, fees, and compliance rules from pretrained knowledge. In FinTech customer support, even a small numerical mistake (e.g. confusing `3%` with `3.49%`, or `T+2 business days` with calendar days) creates compliance and customer-trust risks.

FinBase needs a grounded support assistant that:
- Retrieves policy facts exclusively from its official knowledge-base documents.
- Preserves exact financial figures, percentages, GST, currency values, and conditions.
- Displays traceable source citations (document filename, page, section, and relevance score).
- Clearly abstains when supporting policy information does not exist.

---

## 2. Project Overview

The project consists of:
- **Offline / Admin Ingestion Pipeline:** PyMuPDF PDF extraction → cleaning → structure-aware chunking → Gemini API embeddings (`gemini-embedding-001`, 768-dim) → persistent ChromaDB (`finbase_gemini_knowledge_base`).
- **Online Query Pipeline:** Authenticated customer query → follow-up query rewriting (when needed) → TTL query cache check → Gemini query embedding → ChromaDB vector search (`max_distance=0.40`) + pure-Python BM25 / RRF hybrid fusion → grounded Gemini answer generation → verified citation mapping with similarity scores.
- **Full-Stack Web App:** React/Vite customer chat UI, cookie-based JWT + CSRF auth, Neon PostgreSQL conversation history, and an Admin Dashboard for document management, user management, evaluation analytics, and system health.

---

## 3. Key Features

### Core Requirements
- Six FinBase financial PDFs indexed (`845` chunks, `0` errors).
- Strictly grounded answers via Google Gemini with safe abstention on out-of-scope questions.
- Verified backend-constructed citations (`document`, `page`, `section`, `chunk_id`).
- Persistent conversation history per authenticated user (Neon PostgreSQL + Alembic).
- Interactive React/Vite customer support interface with suggested questions, error handling, and reset.

### Bonus & Production Features Implemented (`10 / 14`)
- **Conversation memory** — PostgreSQL-backed `conversations` / `messages` tables + `conversation_memory.py`.
- **Hybrid search (Vector + BM25)** — Pure-Python Okapi BM25 preserving financial tokens (`₹1,00,000`, `18%`, `T+2`, `15G`) fused with ChromaDB cosine results via weighted Reciprocal Rank Fusion (RRF).
- **Follow-up query rewriting** — Rewrites short/referential follow-ups (e.g. `"What about senior citizens?"`) into standalone search queries using Gemini; skips standalone questions completely for zero extra cost/latency.
- **Confidence / relevance scoring** — Backend returns `similarity_score` & `distance`; UI renders color-coded `% match` badges (`SourceCitations.jsx`).
- **In-memory LRU + TTL query cache** — Caches repeated grounded responses (`max_entries=200`, `ttl_seconds=600`) to cut latency to ~0 ms and save Gemini API quota.
- **Observability & latency logging** — HTTP middleware attaching `X-Request-ID` & `X-Response-Time-Ms` plus structured `retrieval_ms`, `llm_ms`, `total_ms`, and `cache_hit` logs.
- **Evaluation dashboard** — Admin UI (`AdminEvaluation.jsx`) with background RAG evaluation jobs.
- **Automated evaluation** — `test_retrieval.py --evaluate` and `test_rag.py --evaluate`.
- **Unit & integration tests** — 14 backend pytest modules + frontend `node:test` suite.
- **Cost & latency optimization** — Removed local PyTorch / `sentence-transformers` (~1.5 GB) in favor of Gemini Embeddings API (`768`-dim) so the backend fits **Render Free (512 MB RAM)**.

---

## 4. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.11+ | Backend API & RAG pipeline |
| Backend Framework | FastAPI + Uvicorn | REST API, middleware, Swagger docs |
| PDF Extraction | PyMuPDF (`pymupdf`) | Page-level text extraction |
| Embeddings | Google Gemini API (`gemini-embedding-001`, 768-dim) via `google-genai` | Lightweight cloud embeddings (no PyTorch) |
| Vector Database | ChromaDB (`PersistentClient`) | Vector storage, cosine search & metadata filtering |
| Hybrid Search | Pure-Python Okapi BM25 + RRF | Exact financial term & code boosting |
| LLM | Google Gemini (`gemini-3.5-flash-lite`) via `google-genai` | Grounded answer generation & follow-up rewrite |
| App Database | Neon PostgreSQL + SQLAlchemy 2.x + Psycopg 3 + Alembic | Users, sessions, conversations, uploaded docs |
| Auth & Security | JWT (HttpOnly cookies) + bcrypt + CSRF tokens | Role-based auth (`user` / `admin`) |
| Frontend | React 18 + Vite | Responsive chat UI & Admin Dashboard |
| Testing | Pytest + `node:test` | Unit, integration, QA & evaluation tests |

---

## 5. System Architecture

![FinBase System Architecture](docs/system-architecture.jpg)

<details>
<summary>View editable Mermaid source diagram</summary>

```mermaid
flowchart TB
    subgraph Client["Presentation Layer (React 18 + Vite)"]
        UI["Customer Chat UI<br/>(ChatWindow, ChatInput, SourceCitations + % Match Badges)"]
        AUTH_UI["Auth Pages<br/>(Login / Register)"]
        ADMIN_UI["Admin Dashboard<br/>(Overview, Users, Docs, Conversations, Evaluation, Health)"]
    end

    subgraph API["API & Security Layer (FastAPI + Uvicorn)"]
        MW["Observability Middleware<br/>(X-Request-ID, X-Response-Time-Ms, Latency Logs)"]
        CORS["CORS + Cookie Auth + CSRF Verification"]
        ROUTES["REST Routes<br/>/api/auth · /api/chat · /api/conversations · /api/admin · /health"]
    end

    subgraph RAG["RAG Query Pipeline (Zero-PyTorch, Render Free Ready)"]
        REWRITE["Follow-up Query Rewriter<br/>(Gemini, triggered only for follow-ups)"]
        CACHE["LRU + TTL Query Cache<br/>(200 entries · 600s TTL)"]
        QEMB["Query Embedding Service<br/>(gemini-embedding-001 · 768-dim · RETRIEVAL_QUERY)"]
        RET["Hybrid Retriever<br/>(ChromaDB Cosine max_distance=0.40 + BM25 RRF)"]
        CTX["Context Builder<br/>(Deduplication + 6500-char budget)"]
        LLM["Grounded Answer Generator<br/>(gemini-3.5-flash-lite)"]
        GUARD["Hallucination Safeguards<br/>(Citation & Financial Value Checks)"]
    end

    subgraph Ingest["Document Ingestion Pipeline (Offline CLI / Admin Upload)"]
        PDF["FinBase PDFs (sample_1..6.pdf)<br/>& Admin Uploaded PDFs"]
        EXTRACT["PyMuPDF Extractor<br/>(page + source + category)"]
        CLEAN["Text Preprocessing<br/>(preserve ₹, %, GST, T+2, headings)"]
        CHUNK["Structure-Aware Chunking<br/>(845 chunks · deterministic IDs)"]
        DEMB["Document Embedding Service<br/>(gemini-embedding-001 · RETRIEVAL_DOCUMENT)"]
    end

    subgraph Storage["External Services & Storage Layer"]
        CHROMA[("ChromaDB Persistent Store<br/>finbase_gemini_knowledge_base (845 × 768-dim)")]
        BM25[("Pure-Python BM25 Index<br/>(loaded from chunks.jsonl)")]
        PG[("Neon PostgreSQL<br/>users · user_sessions · conversations · messages · uploaded_documents")]
        GEMINI["Google Gemini API<br/>(google-genai SDK)"]
    end

    UI --> MW
    AUTH_UI --> MW
    ADMIN_UI --> MW
    MW --> CORS --> ROUTES

    ROUTES --> PG
    ROUTES --> REWRITE --> CACHE
    CACHE -- "miss" --> QEMB --> GEMINI
    QEMB --> RET
    CHROMA --> RET
    BM25 --> RET
    RET --> CTX --> LLM --> GEMINI
    LLM --> GUARD --> CACHE
    GUARD --> ROUTES

    PDF --> EXTRACT --> CLEAN --> CHUNK
    CHUNK --> DEMB --> GEMINI
    DEMB --> CHROMA
    CHUNK --> BM25
    ROUTES -. "admin PDF upload" .-> PDF
```

</details>

---

## 5.1 Project Folder Structure

```text
FinBase-AI Power-Support-Assistance Support/
├── .gitignore
├── README.md
├── requirement.txt                         # Root copy of backend dependencies
│
├── backend/
│   ├── .env                                # Local secrets (gitignored)
│   ├── .env.example                        # Safe environment variable template
│   ├── alembic.ini                         # Alembic migration config
│   ├── requirements.txt                    # Backend Python dependencies (no PyTorch)
│   │
│   ├── alembic/
│   │   ├── env.py
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 0001_initial_schema.py      # Initial PostgreSQL schema migration
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                       # Pydantic env settings
│   │   ├── database.py                     # SQLAlchemy engine & session (Neon PostgreSQL)
│   │   ├── main.py                         # FastAPI app, CORS, lifespan & observability middleware
│   │   │
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── entities.py                 # User, UserSession, Conversation, Message, UploadedDocument
│   │   │
│   │   ├── prompts/
│   │   │   ├── __init__.py
│   │   │   └── rag_prompt.py               # Grounded FinBase system instruction & prompt builder
│   │   │
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── auth.py                     # /api/auth (register, login, logout, me, refresh)
│   │   │   ├── chat.py                     # /api/chat, /api/conversations, /api/health
│   │   │   ├── admin_dashboard.py          # /api/admin (overview, users, conversations, eval, health)
│   │   │   └── admin_documents.py          # /api/admin/documents (PDF upload & deletion)
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── auth_schema.py              # Auth & admin request/response schemas
│   │   │   └── chat_schema.py              # ChatRequest, ChatResponse, SourceReference (+ score/distance)
│   │   │
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── auth_service.py             # JWT, bcrypt, HttpOnly cookies, CSRF checks
│   │       ├── document_loader.py          # PyMuPDF page-level PDF extraction
│   │       ├── preprocessing.py            # Cleaning preserving financial symbols & headings
│   │       ├── chunking.py                 # Structure-aware chunking with metadata
│   │       ├── embedding_service.py        # Gemini Embeddings API (batching, retryDelay, checkpointing)
│   │       ├── query_embedding.py          # Gemini query embedding (RETRIEVAL_QUERY)
│   │       ├── vector_store.py             # ChromaDB PersistentClient & safe upsert/rebuild
│   │       ├── hybrid_search.py            # Pure-Python Okapi BM25 + weighted RRF fusion
│   │       ├── retrieval.py                # Thresholded ChromaDB + BM25 hybrid retrieval
│   │       ├── query_rewriter.py           # Selective follow-up query rewriter (Gemini)
│   │       ├── query_cache.py              # Thread-safe LRU + TTL in-memory query cache
│   │       ├── llm_service.py              # Google Gemini answer generation service
│   │       ├── rag_pipeline.py             # Full RAG orchestration, grounding & latency tracking
│   │       ├── conversation_memory.py      # Conversation IDs & fallback follow-up resolution
│   │       ├── document_storage.py         # Local / S3-compatible PDF storage backend
│   │       ├── document_ingestion_service.py # Admin PDF upload -> Stages 2–6 pipeline
│   │       ├── rag_evaluation.py           # Automated RAG evaluation metrics
│   │       └── evaluation_jobs.py          # Background admin evaluation runner
│   │
│   ├── data/
│   │   ├── sample_1.pdf                    # Fixed Deposits & Wealth Products
│   │   ├── sample_2.pdf                    # Payments, UPI & Refund Settlement
│   │   ├── sample_3.pdf                    # Credit Cards
│   │   ├── sample_4.pdf                    # Savings Accounts & Banking Operations
│   │   ├── sample_5.pdf                    # Personal Loans
│   │   ├── sample_6.pdf                    # KYC, Compliance & Security
│   │   └── uploads/                        # Admin-uploaded PDFs (gitignored)
│   │
│   ├── extracted/
│   │   ├── extracted_pages.jsonl
│   │   └── extraction_report.json
│   ├── processed/
│   │   ├── processed_pages.jsonl
│   │   └── preprocessing_report.json
│   ├── chunks/
│   │   ├── chunks.jsonl                    # 845 structured chunks
│   │   └── chunking_report.json
│   ├── embeddings/
│   │   ├── embeddings.jsonl                # 845 × 768-dim Gemini vectors
│   │   ├── embedding_report.json
│   │   └── model_info.json
│   ├── vector_store/
│   │   ├── chroma_db/                      # Persistent ChromaDB (gitignored, built from embeddings.jsonl)
│   │   └── vector_store_report.json
│   ├── evaluation/
│   │   ├── retrieval_test_cases.json
│   │   ├── retrieval_report.json           # Live Gemini retrieval evaluation report
│   │   ├── rag_test_cases.json
│   │   └── rag_evaluation_report.json
│   └── scripts/
│       ├── extract_pdfs.py                 # Stage 2 CLI
│       ├── preprocess_documents.py         # Stage 3 CLI
│       ├── chunk_documents.py              # Stage 4 CLI
│       ├── generate_embeddings.py          # Stage 5 CLI (Gemini, restartable & checkpointed)
│       ├── ingest_vector_store.py          # Stage 6 CLI (ChromaDB build/rebuild)
│       ├── test_retrieval.py               # Stage 7 CLI query & evaluation
│       ├── test_rag.py                     # Stage 8 CLI RAG evaluation
│       └── create_admin.py                 # Bootstrap admin user in PostgreSQL
│
├── frontend/
│   ├── .env                                # Local VITE_API_BASE_URL= (uses Vite proxy)
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js                      # Dev proxy: /api & /health -> 127.0.0.1:8000
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── App.css
│       ├── index.css
│       ├── hooks/
│       │   ├── useAuth.js
│       │   └── useChat.js
│       ├── services/
│       │   ├── api.js
│       │   └── api.test.js                 # Frontend unit tests (6/6 passed)
│       └── components/
│           ├── BrandLogo.jsx
│           ├── ChatInput.jsx
│           ├── ChatMessage.jsx
│           ├── ChatSidebar.jsx
│           ├── ChatWindow.jsx
│           ├── ErrorMessage.jsx
│           ├── LoadingIndicator.jsx
│           ├── LoginPage.jsx
│           ├── RegisterPage.jsx
│           ├── SourceCitations.jsx         # Consolidated citations + % match badges
│           ├── StatusIndicator.jsx
│           ├── AdminDocumentsPage.jsx
│           └── admin/
│               ├── AdminDashboard.jsx
│               ├── AdminOverview.jsx
│               ├── AdminUsers.jsx
│               ├── AdminConversations.jsx
│               ├── AdminEvaluation.jsx
│               └── AdminSystemHealth.jsx
│
├── tests/                                  # 14 Pytest modules
│   ├── test_main.py
│   ├── test_document_loader.py
│   ├── test_preprocessing.py
│   ├── test_chunking.py
│   ├── test_embedding_service.py           # Mocked Gemini Embeddings tests (13 tests)
│   ├── test_vector_store.py
│   ├── test_retrieval_service.py
│   ├── test_rag_pipeline.py
│   ├── test_rag_enhancements.py            # BM25/RRF, query rewrite, TTL cache, observability (7 tests)
│   ├── test_rag_quality.py
│   ├── test_chat_api.py
│   ├── test_end_to_end_qa.py
│   ├── test_auth_and_admin.py
│   └── test_admin_dashboard.py
│
└── docs/                                   # Detailed technical & stage guides
    ├── ADMIN_API_DOCUMENTATION.md
    ├── ADMIN_DASHBOARD.md
    ├── AUTHENTICATION_GUIDE.md
    ├── DEPLOYMENT.md
    ├── NEON_DATABASE_SETUP.md
    ├── PDF_UPLOAD_GUIDE.md
    ├── RAG_EVALUATION_DASHBOARD.md
    ├── RAG_EVALUATION_RESULTS.md
    ├── STAGE_11_QA_REPORT.md
    └── UPDATED_ARCHITECTURE.md
```

---

## 6. RAG Pipeline Explanation

1. **Question Validation** — Trims, rejects empty/oversized inputs, checks auth & CSRF.
2. **Follow-up Rewrite** — If conversation history exists and the query is short/referential, Gemini rewrites it into a standalone search query (with safe fallback).
3. **Cache Lookup** — Checks normalized query + `top_k` + filters in the in-memory TTL cache.
4. **Query Embedding** — Generates a normalized `768`-dim Gemini vector (`task_type="RETRIEVAL_QUERY"`).
5. **Hybrid Retrieval** — Queries ChromaDB (`cosine`, `max_distance=0.40`) and fuses accepted hits with pure-Python Okapi BM25 scores via weighted RRF (`0.7` vector / `0.3` BM25). Only chunks that pass the semantic distance gate are returned, preventing keyword noise from breaking out-of-scope abstention.
6. **Context Assembly** — Deduplicates exact and near-duplicate chunks while preserving verbatim financial figures and metadata within a character budget (`max_context_chars=6500`).
7. **Grounded Generation & Verification** — Prompts Gemini to answer strictly from retrieved context, verifies inline citations and financial tokens deterministically, attaches backend-constructed `SourceReference` metadata, and caches valid responses.

---

## 7. Dataset Description

| File | Category Slug | Subject | Chunks |
|---|---|---|---|
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits & Wealth Products | `139` |
| `sample_2.pdf` | `payments_upi_refunds` | Payments, UPI & Refund Settlement | `133` |
| `sample_3.pdf` | `credit_cards` | Credit Cards | `151` |
| `sample_4.pdf` | `savings_banking_operations` | Savings Accounts & Banking Operations | `136` |
| `sample_5.pdf` | `personal_loans` | Personal Loans | `143` |
| `sample_6.pdf` | `kyc_compliance_security` | KYC, Compliance & Security | `143` |
| **Total** | **6 categories** | **All FinBase policies** | **`845`** |

---

## 8. Document Preprocessing & Chunking

- **Extraction:** `backend/app/services/document_loader.py` extracts page-by-page text with source filename, page number, and category metadata.
- **Cleaning:** `backend/app/services/preprocessing.py` removes redundant whitespace/line breaks while preserving section headings, policy clauses, currency (`₹`), percentages (`%`), GST, and timelines (`T+2`).
- **Chunking:** `backend/app/services/chunking.py` creates structure-aware chunks (`backend/chunks/chunks.jsonl`) with deterministic IDs (`chunk_id`), `source`, `category`, `page`, `page_start`, `page_end`, `pages`, `section`, and `chunk_index`.

---

## 9. Embedding Model (Gemini API)

- **Provider:** `google-genai` SDK (`backend/app/services/embedding_service.py`)
- **Model:** `gemini-embedding-001`
- **Dimension:** `768` (L2-normalized for cosine similarity)
- **Task Types:** `RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for customer questions
- **Reliability:** Batch processing (`batch_size=50`), restartable checkpointing to `backend/embeddings/embeddings.jsonl` after every batch, validation against NaN/Inf/dimension mismatch, secret-sanitized errors, and exponential backoff that honors Google's `retryDelay` hint on `429 RESOURCE_EXHAUSTED`.
- **Why Gemini instead of Sentence Transformers:** Removing `sentence-transformers` eliminates ~1.5 GB of PyTorch/CUDA dependencies and drops runtime memory so the backend fits on **Render Free (512 MB RAM)** — while **doubling** retrieval `Precision@5`, `Recall@5`, and `MRR`.

---

## 10. Vector Database (ChromaDB)

- **Persistence path:** `backend/vector_store/chroma_db` (configurable via `CHROMA_PERSIST_DIR`)
- **Active collection:** `finbase_gemini_knowledge_base` (configurable via `CHROMA_COLLECTION_NAME`)
- **Distance metric:** `cosine`
- **Indexed records:** `845 / 845` (`0` failed, `sample verification: passed`)
- **Isolation:** Dedicated Gemini collection ensures old 384-dim Sentence Transformer vectors are never mixed with 768-dim Gemini vectors.

---

## 11. Retrieval Strategy (Hybrid Search)

- **Primary gate:** ChromaDB cosine similarity with empirically tuned `max_distance=0.40` (in-domain FinBase queries scored `0.186–0.335`; out-of-scope queries scored `0.446–0.490`).
- **Secondary boost:** Pure-Python Okapi BM25 (`backend/app/services/hybrid_search.py`) fused via weighted RRF (`0.7` vector + `0.3` BM25). Never introduces chunks rejected by the semantic distance threshold.
- **Metadata filtering:** Supports optional `category` and `source` filters.

---

## 12. LLM & Grounded Prompt Strategy

- **Provider:** `google-genai` SDK (`backend/app/services/llm_service.py`)
- **Model:** `gemini-3.5-flash-lite` (env-configurable via `GEMINI_MODEL`)
- **Safeguards:**
  - System instruction enforces answering strictly from retrieved context.
  - Refuses to call the LLM when no chunks meet `max_distance=0.40`.
  - Backend constructs citations strictly from retrieved metadata — never trusts LLM-invented citations.
  - Deterministic post-check flags unverified financial values and unsupported inline citations.
  - Prompt-injection safe: retrieved documents and user questions are treated purely as data.

---

## 13. API Documentation

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Root service info |
| `GET` | `/health` | Lightweight liveness check |
| `GET` | `/api/health` | Detailed dependency readiness (ChromaDB, DB, LLM) |
| `POST` | `/api/auth/register` | Create user account (sets HttpOnly cookies + CSRF) |
| `POST` | `/api/auth/login` | Sign in |
| `POST` | `/api/auth/logout` | Revoke refresh session & clear cookies |
| `GET` | `/api/auth/me` | Current authenticated user |
| `POST` | `/api/chat` | Ask a question (returns answer, sources with scores, grounded flag) |
| `GET` | `/api/conversations` | List user conversations |
| `GET` | `/api/chat/{conversation_id}/history` | Fetch conversation history |
| `DELETE` | `/api/chat/{conversation_id}` | Delete a conversation |
| `POST` | `/api/admin/documents/upload` | Admin PDF upload → extract → chunk → Gemini embed → ChromaDB |
| `GET` | `/api/admin/*` | Admin overview, users, documents, conversations, evaluation & health |

Every response includes `X-Request-ID` and `X-Response-Time-Ms` headers.

---

## 14. Installation & Setup

### Prerequisites
- Python `3.11+`
- Node.js `18+`
- A **Google Gemini API key** (`GEMINI_API_KEY`)
- A **Neon PostgreSQL** database (`DATABASE_URL` & `DATABASE_URL_UNPOOLED`)

### Install Dependencies

```powershell
# Recommended: create and activate a virtual environment
python -m venv backend/venv
.\backend\venv\Scripts\Activate.ps1

# Install backend dependencies (no PyTorch!)
python -m pip install -r backend/requirements.txt

# Install frontend dependencies
cd frontend
npm install
cd ..
```

---

## 15. Environment Variables

### Backend (`backend/.env` — copy from `backend/.env.example`)

```env
APP_NAME=FinBase Customer Support Assistant
ENVIRONMENT=development
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
FRONTEND_URL=http://localhost:5173

# Neon PostgreSQL
DATABASE_URL=
DATABASE_URL_UNPOOLED=

# Auth (generate: python -c "import secrets; print(secrets.token_urlsafe(48))")
JWT_SECRET_KEY=
ACCESS_TOKEN_EXPIRE_MINUTES=15
REFRESH_TOKEN_EXPIRE_DAYS=7
COOKIE_SECURE=false
COOKIE_SAMESITE=lax
CSRF_PROTECTION_ENABLED=true

# Gemini API (Embeddings + Answer Generation)
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIM=768
GEMINI_EMBEDDING_BATCH_SIZE=50
GEMINI_EMBEDDING_NORMALIZE=true
GEMINI_EMBEDDING_MAX_RETRIES=4
GEMINI_EMBEDDING_RETRY_BASE_SECONDS=1.5
GEMINI_EMBEDDING_TIMEOUT_SECONDS=60

# ChromaDB Vector Store
CHROMA_COLLECTION_NAME=finbase_gemini_knowledge_base
CHROMA_PERSIST_DIR=backend/vector_store/chroma_db
RAG_TOP_K=8
```

### Frontend (`frontend/.env`)

```env
# Leave blank in local dev so Vite proxies /api -> http://127.0.0.1:8000 (zero CORS/IPv6 issues).
# In production (Vercel/Netlify), set this to your deployed backend URL.
VITE_API_BASE_URL=
```

---

## 16. Running Locally

### One-time Database & Vector Store Setup
```powershell
# 1. Create PostgreSQL tables via Alembic
cd backend
python -m alembic upgrade head
cd ..

# 2. (Only if regenerating) Embed all 845 chunks via Gemini API (restartable, checkpointed)
python backend/scripts/generate_embeddings.py

# 3. Build ChromaDB collection from backend/embeddings/embeddings.jsonl
python backend/scripts/ingest_vector_store.py --rebuild

# 4. (Optional) Bootstrap an Admin account
python backend/scripts/create_admin.py
```

### Start Both Servers

**Terminal 1 — Backend (from project root):**
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Runs at `http://127.0.0.1:8000` (Swagger Docs: `http://127.0.0.1:8000/docs`).

**Terminal 2 — Frontend:**
```powershell
cd frontend
npm run dev
```
Runs at `http://localhost:5173`. Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`.

---

## 17. Testing & Evaluation Results

### Commands

```powershell
# Backend unit & integration tests
python -m pytest tests/test_rag_enhancements.py tests/test_embedding_service.py tests/test_rag_pipeline.py tests/test_retrieval_service.py -v

# Live retrieval evaluation (uses Gemini Embeddings API)
python backend/scripts/test_retrieval.py --evaluate

# Frontend unit tests & production build
cd frontend
npm test
npm run build
```

### Verified Test Results
- **Backend RAG & enhancement tests:** `30 / 30 passed` (`7.21s`)
- **Frontend unit tests (`node:test`):** `6 / 6 passed`
- **Frontend production build (`vite build`):** Passed cleanly (`1.57s`)

### Measured Retrieval Evaluation (Before vs. After Gemini Migration)

Evaluated over the 8-case benchmark (`backend/evaluation/retrieval_test_cases.json` — 6 in-domain queries across all 6 PDFs + 2 out-of-scope abstention queries):

| Metric | Old (`all-MiniLM-L6-v2`, 384-dim) | New (`gemini-embedding-001`, 768-dim) |
|---|---|---|
| Indexed Chunks | `845` | `845` (`0` failed) |
| Active Collection | `finbase_knowledge_base` | `finbase_gemini_knowledge_base` |
| Expected Source Match Rate | `1.0` | **`1.0`** |
| **Precision@5** | `0.0667` | **`0.1333`** (**2× higher**) |
| **Recall@5** | `0.3333` | **`0.6667`** (**2× higher**) |
| **MRR** | `0.2083` | **`0.4167`** (**2× higher**) |
| **No-result Accuracy** | `1.0` (`max_distance=0.70`) | **`1.0`** (`max_distance=0.40`) |

Report saved at [backend/evaluation/retrieval_report.json](backend/evaluation/retrieval_report.json).

---

## 18. Deployment Guide (Render Free + Vercel/Netlify)

### Backend on Render Free (512 MB RAM)
- **Root Directory:** *(leave blank — repo root)*
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install -r backend/requirements.txt && python backend/scripts/ingest_vector_store.py --rebuild
  ```
- **Start Command:**
  ```bash
  uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
  ```
- **Environment Variables:**
  - `ENVIRONMENT=production`
  - `GEMINI_API_KEY`, `DATABASE_URL`, `JWT_SECRET_KEY`
  - `GEMINI_MODEL=gemini-3.5-flash-lite`
  - `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
  - `GEMINI_EMBEDDING_DIM=768`
  - `CHROMA_COLLECTION_NAME=finbase_gemini_knowledge_base`
  - `CHROMA_PERSIST_DIR=backend/vector_store/chroma_db`
  - `CORS_ORIGINS=https://<your-frontend-domain>`
  - `FRONTEND_URL=https://<your-frontend-domain>`
  - `COOKIE_SECURE=true`
  - `COOKIE_SAMESITE=none`

> **Persistence note:** Render Free uses an ephemeral filesystem. Rebuilding ChromaDB in the **Build Command** from the committed `backend/embeddings/embeddings.jsonl` ensures the 845 vectors are always present on deploy/restart without hitting Gemini rate limits.

### Frontend on Vercel / Netlify
- **Root Directory:** `frontend`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Environment Variable:** `VITE_API_BASE_URL=https://<your-render-backend-url>`

---

## 19. Limitations

- **Gemini Free Tier embedding rate limit:** `100` embed requests/minute (handled automatically during bulk ingestion with checkpointing and `retryDelay` backoff).
- **Single-process in-memory cache:** The LRU/TTL query cache resets on server restart and isn't shared across multiple backend workers.
- **PDF-only ingestion:** Non-PDF formats (`.docx`, `.txt`, `.csv`) are not yet supported.
- **No response streaming yet:** `POST /api/chat` returns complete JSON responses rather than SSE token streaming.

---

## 20. Future Improvements

- **API-based / lightweight reranking** (without re-introducing PyTorch).
- **SSE streaming responses** for faster perceived time-to-first-token.
- **Multi-format document loaders** (`.docx`, `.csv`, `.txt`).
- **Redis-backed distributed cache** for multi-worker production scaling.
- **Expanded evaluation dataset** (25–30+ multi-hop & comparison questions with manual answer-key scoring).
- **Optional Dockerfile** for portable container deployments.
