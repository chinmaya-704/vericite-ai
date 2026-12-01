# VeriCite AI — Self-Corrective Document Intelligence Platform

> **Status:** Planning & Setup Blueprint (ready to clone on GPU workstation and begin Phase 1 implementation)

VeriCite AI is a 100% local, zero-API-key, self-corrective RAG document intelligence platform built with a three-service monorepo architecture:

1. **`apps/web`** — **Next.js (App Router, TypeScript, Tailwind CSS)**: Split-screen interactive PDF viewer with verbatim citation highlighting, SSE streaming chat, trust badges, Pipeline X-Ray trace drawer, and Naive vs. VeriCite benchmark modal.
2. **`apps/api`** — **NestJS (TypeScript, Prisma ORM, PostgreSQL)**: Document ingestion gateway, ordered `(docId, chunkIndex)` chunk key-value store for RSE, SSE progress/query streaming, and typed bridge to the ML engine.
3. **`apps/ai-worker`** — **FastAPI (Python 3.11+, LangChain, Hugging Face Transformers, Sentence-Transformers, FAISS)**: 100% local ML inference engine (CCH, HyPE, HyDE fallback, CrossEncoder reranking, RSE maximum-subarray segmentation, retrieval/hallucination grading, and verbatim citation extraction).

---

## Technical Standards & Constraints

- **Zero external paid APIs:** No OpenAI, Cohere, or Groq. All LLM, embedding, and reranking workloads run locally via Hugging Face:
  - **LLM:** `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct`
  - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
  - **Reranker:** `BAAI/bge-reranker-base`
- **Singleton model loading:** All models load **once** at FastAPI startup via `lifespan` events (never inside request handlers or thread pools).
- **Deterministic inference:** Use `do_sample=False` and `return_full_text=False` on Hugging Face text-generation pipelines for deterministic grading and clean JSON parsing.
- **Strict typing:** Strict TypeScript across `apps/web` and `apps/api`; Pydantic v2 schemas across `apps/ai-worker`.

---

## Target Monorepo Directory Structure

```text
vericite-ai/
├── docker-compose.yml              # PostgreSQL + Redis (optional) + service orchestration
├── apps/
│   ├── web/                        # Next.js Frontend
│   │   ├── src/app/
│   │   │   ├── page.tsx            # Document upload & workspace selector
│   │   │   └── workspace/[docId]/page.tsx  # Split-screen Chat + PDF Highlighter + X-Ray Drawer
│   │   ├── src/components/
│   │   │   ├── PdfViewer.tsx       # PDF rendering with verbatim text search & highlight overlay
│   │   │   ├── ChatPanel.tsx       # SSE streaming chat with citation pills & trust badges
│   │   │   ├── PipelineXRay.tsx    # Collapsible drawer showing HyPE/HyDE, RSE chart, & grader scores
│   │   │   └── BenchmarkModal.tsx  # Side-by-side Naive Top-K vs. CCH+HyPE+RSE metrics view
│   │   └── src/lib/api.ts          # Typed NestJS API & EventSource (SSE) client
│   │
│   ├── api/                        # NestJS Backend Gateway
│   │   ├── prisma/schema.prisma    # Document, DocumentChunk (KV store), ChatMessage, EvalRun
│   │   └── src/
│   │       ├── documents/          # PDF upload (Multer), metadata storage, SSE indexing stream
│   │       ├── chat/               # Query orchestration, SSE streaming, citation persistence
│   │       ├── chunks/             # Fast ordered chunk KV lookup by (docId, chunkIndex) for RSE
│   │       └── ai-bridge/          # Typed HTTP client communicating with apps/ai-worker
│   │
│   └── ai-worker/                  # Python FastAPI ML Engine
│       ├── main.py                 # FastAPI app + singleton model registry (LLM, Embedder, Reranker)
│       ├── schemas.py              # Pydantic models (GradeDocuments, GradeHallucinations, HighlightDocuments)
│       └── pipelines/
│           ├── ingestion.py        # Zero-overlap splitting + CCH Title Gen + HyPE Question Indexing (FAISS)
│           ├── retrieval.py        # HyPE search + HyDE fallback + CrossEncoder Rerank + RSE Max-Subarray
│           └── verification.py     # Retrieval Grader + Grounded Generator + Hallucination Grader + Verbatim Citations
```

---

## Hardware & GPU Setup Guide (HP Victus — RTX 3050 4 GB VRAM)

Running ML inference on the **HP Victus (RTX 3050 4 GB VRAM)** is ~5×–15× faster than a CPU-only laptop because both ingestion (CCH + HyPE per chunk) and query verification (HyDE + CrossEncoder + Retrieval Grader + Generator + Hallucination Grader + Citation Extractor) perform multiple neural-network passes.

### 4 GB VRAM Budget Strategy

Windows reserves ~0.3–0.5 GB of VRAM for the display, leaving ~3.5 GB usable. Loading `Qwen2.5` in full `float32` will cause `CUDA out of memory`. Instead, we will use **4-bit NF4 quantization (`bitsandbytes`)** or `float16` + configurable device placement:

| Model | Naive `float32` | Target Setup for 4 GB RTX 3050 |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | ~6.0 GB *(OOM)* | **~1.2–1.5 GB** (4-bit NF4) or **~3.1 GB** (`float16`) |
| `Qwen/Qwen2.5-3B-Instruct` | ~12.0 GB *(OOM)* | **~2.2–2.5 GB** (4-bit NF4) |
| `BAAI/bge-reranker-base` | ~1.1 GB | **~0.55 GB** (`float16` on GPU) or **0 GB VRAM** (on CPU) |
| `sentence-transformers/all-MiniLM-L6-v2` | ~0.09 GB | **~0.09 GB** (GPU or CPU) |

**Recommended configuration for 4 GB VRAM:**
- Run **`Qwen/Qwen2.5-1.5B-Instruct` (or `3B-Instruct`) in 4-bit (`bitsandbytes`) on CUDA**.
- Run **`all-MiniLM-L6-v2`** and **`BAAI/bge-reranker-base`** on **CPU** (or `float16` on GPU if using `1.5B` 4-bit) to preserve VRAM for LLM KV-cache during long contexts.
- Make device & precision **environment-driven** in `apps/ai-worker/.env` so the repo works on both GPU and CPU machines without code edits:
  ```env
  LLM_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
  LLM_DEVICE=auto
  LLM_QUANTIZATION=4bit        # options: 4bit | fp16 | none
  EMBED_DEVICE=cpu             # options: cuda | cpu
  RERANK_DEVICE=cpu            # options: cuda | cpu
  ```

---

## Prerequisites & Installations (On HP Victus)

Install/verify these before starting Phase 1 coding:

### 1. NVIDIA GPU Driver (No Full CUDA Toolkit Required)
1. Install or update the latest **NVIDIA Game Ready or Studio Driver** for Windows (PyTorch bundles its own CUDA runtime and only needs the system driver).
2. Open a new PowerShell terminal and verify:
   ```powershell
   nvidia-smi
   ```
   Confirm your **RTX 3050** and driver/CUDA version appear.

### 2. Git & Node.js + `pnpm`
1. Install **Git for Windows** (`git --version`).
2. Install **Node.js LTS** (v20, v22, or v24) (`node -v`).
3. Install **`pnpm`** globally (recommended for monorepo workspaces):
   ```powershell
   npm install -g pnpm
   pnpm -v
   ```

### 3. `uv` + Python 3.11
> **Why Python 3.11?** Global Python 3.14+ often lacks prebuilt wheels for `faiss-cpu`, `torch`, and `bitsandbytes`. `uv` lets us install and isolate Python 3.11 cleanly per project.

1. Install `uv` (if not already installed):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. Install Python 3.11 via `uv`:
   ```powershell
   uv python install 3.11
   ```
3. *(Later, during Phase 3 setup, we will install CUDA PyTorch in the local venv with `--index-url https://download.pytorch.org/whl/cu124` or `cu126`.)*

### 4. Docker Desktop & Disk Space
1. Install **Docker Desktop** for Windows.
2. In Docker Desktop: **Settings → General → Enable "Use the WSL 2 based engine"**.
   - WSL 2 automatically supports NVIDIA GPU passthrough for containers when needed.
   - *Tip for dev:* Running **only PostgreSQL** in Docker and running `web`, `api`, and `ai-worker` natively (`pnpm` + `uv`) gives faster hot-reload and avoids Docker VM RAM overhead.
3. Ensure **~15–20 GB of free disk space** for PostgreSQL images, Python ML dependencies, and cached Hugging Face model weights.

*(No Hugging Face CLI login or external API keys are required—public models download automatically on first startup.)*

---

## Detailed Plan of Action

### Phase 1: Monorepo & Infrastructure Scaffolding
1. Initialize the workspace monorepo (`apps/web`, `apps/api`, `apps/ai-worker`), root `package.json`, `.gitignore`, and `.env.example`.
2. Author `docker-compose.yml`:
   - **PostgreSQL 16** with persistent volume.
   - **Redis** *(optional — based on final queue/SSE decision)*.
   - **Service orchestration** for `ai-worker`, `api`, and `web`, mounting a persistent Hugging Face cache volume (`/root/.cache/huggingface`) so models are not re-downloaded across container rebuilds.

### Phase 2: Database Schema & NestJS Core Backend (`apps/api`)
1. **Prisma Schema (`prisma/schema.prisma`):**
   - `Document`: `id`, `filename`, `storagePath`, `pageCount`, `status` (`PROCESSING | READY | FAILED`), `errorMessage`, `createdAt`.
   - `DocumentChunk`: `id`, `docId`, `chunkIndex`, `pageNumber`, `content`, `cchTitle`, `hypeQuestions` (`Json`), `charStart`, `charEnd`, with `@@unique([docId, chunkIndex])` for fast ordered chunk KV lookups in RSE.
   - `ChatMessage`: `id`, `docId`, `role` (`USER | ASSISTANT`), `content`, `citations` (`Json`), `trustBadge`, `pipelineTrace` (`Json`), `createdAt`.
   - `EvalRun`: `id`, `docId`, `query`, `naiveMetrics` (`Json`), `vericiteMetrics` (`Json`), `createdAt`.
2. **Chunks Module (`src/chunks/`):**
   - Batch insert endpoint for ingestion + fast range/index lookup (`GET /chunks/:docId?indices=...` and `GET /chunks/:docId/range?start=...&end=...`) used by `ai-worker` during RSE segment reconstruction.
3. **AI Bridge Module (`src/ai-bridge/`):**
   - Typed HTTP + NDJSON/SSE streaming client talking to FastAPI `ai-worker`, mirroring Python Pydantic schemas in TypeScript interfaces.
4. **Documents Module (`src/documents/`):**
   - `POST /documents/upload` (Multer PDF upload + DB creation + async ingestion trigger).
   - `GET /documents/:id/file` (streams raw PDF bytes for `PdfViewer.tsx`).
   - `GET /documents/:id/events` (SSE stream reporting `parsing` → `chunking` → `cch_generation` → `hype_indexing` → `ready`).
   - `GET /documents`, `GET /documents/:id`, `DELETE /documents/:id`.
5. **Chat & Benchmark Module (`src/chat/`):**
   - `POST /chat/:docId/stream` (SSE): orchestrates query execution via `ai-bridge`, streams real-time X-Ray stage events (`hype_search`, `hyde_fallback`, `rerank`, `rse_segments`, `retrieval_grade`, `generation`, `hallucination_grade`, `citations`), and saves `ChatMessage` + citations + trace.
   - `POST /chat/:docId/benchmark`: runs **Naive Top-K** vs. **CCH + HyPE + RSE** side-by-side and persists an `EvalRun`.

### Phase 3: Local ML Engine (`apps/ai-worker` — FastAPI)
1. **Singleton Model Registry (`main.py`):**
   - FastAPI `lifespan` handler loads the LLM (`Qwen2.5`), Embedder (`all-MiniLM-L6-v2`), and Reranker (`BAAI/bge-reranker-base`) **once** into `app.state`.
   - Deterministic generation wrapper (`do_sample=False`, `return_full_text=False`) with chat-template formatting, JSON extraction, and Pydantic validation/repair.
2. **Pydantic Schemas (`schemas.py`):**
   - `GradeDocuments`, `GradeHallucinations`, `HighlightDocuments`, ingestion/query stream event models, and benchmark metric schemas.
3. **Ingestion Pipeline (`pipelines/ingestion.py`):**
   - Page-aware PDF text extraction (`pymupdf` / `pypdf`).
   - **Zero-overlap splitting** (`chunk_overlap=0`) so RSE contiguous segment merging never duplicates text.
   - **CCH (Contextual Chunk Headers):** Generate concise document/section context header per chunk.
   - **HyPE (Hypothetical Prompt Embeddings):** Generate hypothetical user questions per chunk, embed them into a persisted per-document **FAISS** (`IndexFlatIP`) index mapped to `chunkIndex`, and save chunks to NestJS `chunks` KV store.
4. **Retrieval Pipeline (`pipelines/retrieval.py`):**
   - **HyPE Search:** Query FAISS index with embedded user query.
   - **HyDE Fallback:** If top similarity or Retrieval Grader pass count falls below threshold, generate a hypothetical answer via Qwen, embed it, and re-query FAISS.
   - **CrossEncoder Rerank:** Fetch candidate chunks from NestJS `chunks` KV endpoint and score `(query, CCH + content)` with `BAAI/bge-reranker-base`.
   - **RSE (Relevant Segment Extraction):** Transform chunk reranker scores (`score - threshold`) and apply **Maximum Subarray** extraction over ordered chunk indices to merge adjacent chunks into cohesive segments.
5. **Verification Pipeline (`pipelines/verification.py`):**
   - **Retrieval Grader:** Validate relevance of candidate segments (`GradeDocuments`); trigger HyDE fallback if insufficient segments pass.
   - **Grounded Generator:** Generate response strictly from surviving RSE segments with inline citation markers.
   - **Hallucination Grader:** Check generated claims against source segments (`GradeHallucinations`); if unsupported claims exist, run a bounded self-correction pass and compute the trust badge.
   - **Verbatim Citations (`HighlightDocuments`):** Extract exact source substrings + `chunkIndex` + `pageNumber`, verified against chunk text so PDF highlights match reliably.

### Phase 4: Interactive Frontend (`apps/web` — Next.js)
1. **Typed Client (`src/lib/api.ts`):** REST + SSE (`EventSource` / fetch-stream) client with strict TypeScript DTOs.
2. **Document Selector & Upload (`src/app/page.tsx`):** Drag-and-drop PDF upload, live SSE indexing progress bar, and workspace launcher.
3. **Split-Screen Workspace (`src/app/workspace/[docId]/page.tsx`):** Side-by-side PDF viewer and streaming chat, plus toggleable X-Ray drawer and Benchmark modal.
4. **PDF Highlighter (`src/components/PdfViewer.tsx`):** Renders PDF pages with selectable text layer; clicking a citation pill scrolls to `pageNumber` and highlights the exact verbatim quote.
5. **Streaming Chat (`src/components/ChatPanel.tsx`):** Real-time token/stage updates, clickable citation pills (`[p. X · Chunk Y]`), and Groundedness/Trust badges (`Verified`, `Self-Corrected`, `Low Confidence`).
6. **Pipeline X-Ray Drawer (`src/components/PipelineXRay.tsx`):** Visualizes HyPE vs. HyDE route, CrossEncoder scores + RSE contiguous segment chart, Retrieval Grader verdicts, and Hallucination Grader details.
7. **Benchmark Modal (`src/components/BenchmarkModal.tsx`):** Side-by-side comparison of **Naive Top-K** vs. **CCH + HyPE + RSE** (latency, relevance/precision, groundedness, and chunk/segment efficiency).

### Phase 5: Integration & End-to-End Verification
1. Run Prisma migrations and verify FastAPI startup model loading on RTX 3050.
2. Run TypeScript checks (`apps/web`, `apps/api`) and Python unit tests (RSE Max-Subarray logic, Pydantic JSON parsing, verbatim quote verification).
3. Run end-to-end smoke test: upload sample PDF → observe SSE indexing → ask query → inspect X-Ray drawer → click citation pill to verify PDF scroll & highlight → run Benchmark Modal.

---

## Decisions to Confirm Before Starting Phase 1

When you clone this repo on your HP Victus and are ready to code, confirm these choices:

1. **Repo Root Layout:** Scaffold directly in the repository root (`./apps/`, `./docker-compose.yml`), or inside a nested `./vericite-ai/` folder?
2. **Local LLM Choice:** Default to **`Qwen/Qwen2.5-1.5B-Instruct`** (faster, fits comfortably in 4 GB VRAM) or **`Qwen/Qwen2.5-3B-Instruct`** (in 4-bit NF4 quantization)?
3. **Package Manager & Framework Versions:**
   - **`pnpm`** workspaces (recommended) vs. `npm` workspaces?
   - Use latest stable **NestJS v11** (since NestJS v12 is not released yet) and latest stable **Next.js**?
4. **Redis:** Include **Redis** in `docker-compose.yml` (e.g., BullMQ background jobs + SSE pub/sub), or keep the stack simpler with **PostgreSQL + direct NestJS-to-FastAPI streaming**?
5. **Ingestion Optimization:** Combine CCH title + HyPE question generation into **one structured JSON LLM call per chunk** (2× faster PDF ingestion) instead of two separate calls per chunk?
6. **Benchmark Mode:** Run dynamic **Naive Top-K vs. CCH+HyPE+RSE** comparison on the active document & query (scored by `bge-reranker-base` + `Qwen` groundedness grader), and/or include a preset multi-question evaluation runner?
