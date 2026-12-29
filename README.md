# FinSight: Hybrid SQL + RAG Financial Analyst

An enterprise financial intelligence application covering **Apple (`AAPL`)**, **Microsoft (`MSFT`)**, and **NVIDIA (`NVDA`)** (FY2023–FY2025) — plus **Bring Your Own Data** (`.csv`, `.xlsx`, `.pdf`) — by combining read-only SQLite metrics with Weaviate Cloud hybrid search, Cohere reranking, and strictly grounded Gemini synthesis, served through a single-file Three.js WebGL UI ([index.html](index.html)) for **\$0/month** deployment on **Render (Free Web Service)**.

---

## Architecture

```mermaid
flowchart LR
    U["User Query & Upload (WebGL index.html)"] --> API["FastAPI Backend (/, /upload, /query, /session)"]
    API --> R["Query Router (gemini-3.5-flash-lite JSON)"]
    R -- "In-Scope: SQL / HYBRID" --> SQL["Safe Text-to-SQL (SELECT-only + SQLite ?mode=ro)"]
    R -- "In-Scope: RAG / HYBRID" --> W["Weaviate Cloud Hybrid Search (BM25 + gemini-embedding-2)"]
    W -- "Top-20 Prefetch + Metadata Filters" --> CR["Cohere Rerank API (rerank-v3.5 -> Top-5)"]
    R -- "Out-of-Scope" --> REF["Deterministic Refusal Guardrail"]
    SQL --> S["Citation Synthesizer (gemini-4-hydrogen)"]
    CR -- "Passes Relevance Threshold" --> S
    CR -- "Below Threshold" --> REF
    S --> OUT["Cited Answer [Doc.pdf, p. X] + SQL + Telemetry"]
```

---

## Key Engineering Highlights (Free-Tier & Low-RAM Design)

| Layer | Choice | Why |
| :--- | :--- | :--- |
| **LLM Routing & SQL** | `gemini-3.5-flash-lite` (`google-genai`) | Fast structured JSON routing (`SQL` / `RAG` / `HYBRID`) and Text-to-SQL |
| **Final Synthesis** | `gemini-4-hydrogen` (`google-genai`) | High-reasoning synthesis with strict inline `[Doc.pdf, p. X]` citations |
| **Embeddings** | `gemini-embedding-2` (768d) | Compact dense vectors (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) |
| **Vector Store** | Weaviate Cloud Free Sandbox (`weaviate-client` v4) | Native BM25 + dense hybrid search with `company`, `fiscal_year`, `page_number` filters |
| **Reranker** | Cohere Rerank API (`rerank-v3.5`) | API-based cross-encoder reranking (zero local PyTorch/HF RAM overhead on Render) |
| **SQL Store** | Committed `data/financials.db` (`?mode=ro`) | Zero-expiry read-only SQLite; `validate_sql()` allows `SELECT` only |
| **Resilience** | `tenacity` exponential backoff | Handles HTTP `429` rate limits and transient `503` spikes automatically |

---

## Project Structure

```text
├── data/
│   ├── financials.db                 # Read-only SQLite DB (tracked in Git)
│   └── raw_pdfs/                     # Local 10-K PDFs (gitignored after Weaviate indexing)
├── src/
│   ├── config.py                     # pydantic-settings typed configuration
│   ├── retry.py                      # Exponential backoff + jitter for 429/5xx
│   ├── schemas.py                    # Shared Pydantic contracts
│   ├── ingestion/
│   │   ├── seed_sqlite.py            # Seeds Apple, Microsoft, NVIDIA FY2023-FY2025 metrics
│   │   ├── generate_sample_pdfs.py   # Generates 6 multi-page 10-K briefing PDFs via PyMuPDF
│   │   ├── parse_pdfs.py             # Page-level PyMuPDF parser + Markdown table extraction
│   │   └── index_weaviate.py         # Local batch embedder + Weaviate Cloud indexer
│   ├── retrieval/
│   │   ├── sql_engine.py             # Safe SELECT-only Text-to-SQL engine
│   │   ├── hybrid_search.py          # Weaviate v4 hybrid search + metadata filters
│   │   └── reranker.py               # Cohere v2 rerank wrapper
│   ├── agent/
│   │   ├── router.py                 # Structured SQL / RAG / HYBRID / scope router
│   │   ├── synthesizer.py            # Grounded citation synthesizer + refusal guardrails
│   │   └── pipeline.py               # End-to-end FinSightPipeline orchestrator
│   └── api/
│       └── main.py                   # FastAPI (/, /health, /upload, /query, /session)
├── eval/
│   ├── golden_dataset.json           # 36 curated SQL, RAG, Hybrid, and Refusal test cases
│   ├── evaluate.py                   # Baseline Dense RAG vs. Hybrid + Rerank benchmark
│   └── failure_analysis_template.md  # Error analysis & remediation log template
├── index.html                        # Self-contained Three.js WebGL UI (Default + Custom Upload)
├── Dockerfile                        # Slim python:3.11-slim Render image (< 512 MB RAM)
├── render.yaml                       # Render Free Web Service blueprint
├── requirements.txt                  # Slim backend runtime dependencies
└── requirements-local.txt            # Local ingestion & evaluation dependencies
```

---

## Local Setup & Data Ingestion (Windows PowerShell)

1. **Create a virtual environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`, and `COHERE_API_KEY` in `.env`.

3. **Seed SQLite, generate/parse PDFs, and index into Weaviate Cloud:**
   ```powershell
   python -m src.ingestion.seed_sqlite
   python -m src.ingestion.generate_sample_pdfs   # or place real 10-K PDFs in data/raw_pdfs/
   python -m src.ingestion.parse_pdfs
   python -m src.ingestion.index_weaviate --recreate --batch-size 20 --batch-delay 1.0
   ```

4. **Run the FastAPI backend + WebGL UI locally:**
   ```powershell
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open **`http://localhost:8000`** directly (FastAPI serves `index.html` at `/`), or optionally serve `index.html` standalone via `python -m http.server 3000`.

---

## Evaluation Benchmark (`eval/evaluate.py`)

Run the 36-question golden benchmark comparing **Baseline Dense RAG** (`alpha=1.0`, no reranking) against **Hybrid Search + Cohere Reranking** (`alpha=0.5`, top-20 → top-5):

```powershell
# Smoke test on first 4 questions
python -m eval.evaluate --limit 4 --delay 4.0

# Full 36-question benchmark (saves eval/results/eval_report.json & benchmark_summary.md)
python -m eval.evaluate --synth-model gemini-3.5-flash-lite --delay 4.0
```

Measured results across `eval/golden_dataset.json` (36 questions: 10 SQL, 10 RAG, 10 Hybrid, 6 Refusal; `--synth-model gemini-3.5-flash-lite`, `--delay 4.0`):

| Pipeline Mode | Context Recall | Faithfulness | Answer Relevancy | SQL Execution Accuracy | Avg Latency (s) | Refusal Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Dense RAG (`alpha=1.0`, no rerank) | 100.0% | 100.0% | 100.0% | 97.5% | 6.10s | 100.0% |
| Hybrid Search + Cohere Rerank (`alpha=0.5`, top-20 -> top-5) | 95.0% | 100.0% | 100.0% | 100.0% | 7.38s | 100.0% |

**Failure Analysis Highlights** (see [eval/failure_analysis_template.md](eval/failure_analysis_template.md)):
- **`sql-07` (`baseline`, `sql=0.5`):** SQL returned `company_name='NVIDIA'` instead of `ticker='NVDA'`; answer correctness remained `100%` (`faith=1.00`, `rel=1.00`).
- **`hyb-09` (`hybrid`, `recall=0.0`):** With metadata filters narrowing `NVIDIA_2024_10K.pdf` to 6 pages, Cohere rerank kept `p.1, p.2, p.4, p.5, p.6` in top-5 and ranked `p.3` 6th (`top_n=5`); `faith=1.00`, `rel=1.00`, `sql=1.0`. On larger multi-hundred-page SEC filings, increasing `RERANK_TOP_N` or combining `BM25 + Rerank` yields stronger gains over dense-only top-5.

---

## 100% Free Cloud Deployment (Render Free Web Service)

1. Push this repository to GitHub (verify `.env` and `data/raw_pdfs/*.pdf` are **not** committed, while `data/financials.db` and `index.html` **are** committed).
2. In the [Render Dashboard](https://dashboard.render.com/), click **New +** → **Blueprint** and connect your GitHub repository (Render detects `render.yaml` automatically).
3. Enter the 4 secret environment variables prompted by Render:
   - `GEMINI_API_KEY`
   - `WEAVIATE_URL`
   - `WEAVIATE_API_KEY`
   - `COHERE_API_KEY`
4. Deploy and wait for `/health` to return `200 OK`. Open your Render URL (`https://finsight-api.onrender.com/`) to use the full 3D WebGL UI + Default/Custom Upload Analyst directly! *(Optional: host `index.html` on GitHub Pages and point the Backend URL field to your Render URL.)*
