# Multi-Agent Enterprise Intelligence System

A low-latency, async Python **Multi-Agent Enterprise Intelligence System** powered by **Google Gemini** (`google-genai`), **FastAPI**, and **Server-Sent Events (SSE)** streaming. It unifies **chunked PDF/document RAG**, **read-only Text-to-SQL**, and **live web research** behind a fast intent router, multi-source reasoning, and automated fact-checking.

---

## Architecture

```mermaid
flowchart TD
    U["User Query (FastAPI SSE)"] --> C{"Two-Tier Semantic Cache\n(L1 Exact + L2 Cosine Vector)"}
    C -- "Hit (<20ms)" --> S["Stream Cached Response"]
    C -- "Miss" --> R["Fast Intent Router\n(Structured Output)"]

    R -->|"Parallel Fan-Out\n(asyncio.gather + timeouts)"| D["1. Document Retrieval Agent\n(Chunked PDF/MD + Hybrid Search)"]
    R -->|"If structured metrics needed"| Q["2. SQL Database Agent\n(Cached Schema + Read-Only SQLite)"]
    R -->|"If external info needed"| W["3. Web Research Agent\n(Pooled Async HTTP)"]

    D --> M["Merged Evidence Context"]
    Q --> M
    W --> M

    M -->|"Complex synthesis"| RE["4. Reasoning Agent"]
    M -->|"Simple lookup fast-path"| RG["6. Response Generation Agent\n(SSE Token Streaming)"]
    RE --> FC["5. Fact-Checking Agent\n(Groundedness Audit)"]
    FC --> RG
```

---

## Key Low-Latency Design Patterns

- **Two-Tier Semantic Cache (`app/cache/semantic_cache.py`)**: L1 normalized exact-match lookup (`~0.01 ms`) + L2 vector cosine similarity (`>= 0.90`) with TTL and bounded `max_entries` eviction.
- **Selective Intent Routing (`app/agents/router.py`)**: Uses Gemini structured output (`RouteDecision`) to activate *only* the agents needed for a query—skipping unused retrieval, reasoning, and fact-checking steps.
- **Parallel Fan-Out with Strict Timeouts (`app/orchestrator.py`)**: `DocumentRetrievalAgent`, `SQLDatabaseAgent`, and `WebResearchAgent` run concurrently via `asyncio.gather()` + `asyncio.wait_for()`, so wall-clock retrieval time is bounded by the slowest active agent rather than their sum.
- **Pre-Warmed Startup (`app/main.py`)**: Seeds SQLite (`data/enterprise.db`), generates the sample multi-page PDF (`data/docs/enterprise_intelligence_handbook_2026.pdf`), indexes all overlapping document chunks in parallel, and caches the SQL schema at startup.
- **Token Streaming (SSE)**: Streams tokens immediately via `EventSourceResponse` for minimal Time-To-First-Token (TTFT).

---

## Agents Overview

| Agent | File | Responsibility |
| :--- | :--- | :--- |
| **Router Agent** | `app/agents/router.py` | Classifies intent and selects minimal required agents + reasoning/fact-check flags. |
| **1. Document Retrieval Agent** | `app/agents/doc_retriever.py` | Hybrid vector + keyword search over overlapping PDF/MD/TXT chunks (`chunk_size=500`, `chunk_overlap=100`). |
| **2. SQL Database Agent** | `app/agents/sql_agent.py` | Schema-cached Text-to-SQL with strict `SELECT`-only guard, `LIMIT 50`, and single-retry self-correction. |
| **3. Web Research Agent** | `app/agents/web_research.py` | Connection-pooled `httpx.AsyncClient` search for external/live context. |
| **4. Reasoning Agent** | `app/agents/reasoning.py` | Synthesizes multi-source evidence for analytical and comparative queries. |
| **5. Fact-Checking Agent** | `app/agents/fact_checker.py` | Audits draft analysis against raw retrieved evidence (`is_grounded`, `confidence_score`, `flagged_claims`). |
| **6. Response Generation Agent** | `app/agents/responder.py` | Streams concise, cited, executive-ready answers. |

---

## Project Structure

```text
MultiAgent/
├── app/
│   ├── main.py                  # FastAPI server, SSE endpoint & interactive browser UI
│   ├── config.py                # Pydantic settings (models, timeouts, chunking, cache)
│   ├── models.py                # Shared Pydantic schemas
│   ├── orchestrator.py          # Async parallel fan-out, fallbacks & streaming
│   ├── agents/
│   │   ├── router.py
│   │   ├── doc_retriever.py
│   │   ├── sql_agent.py
│   │   ├── web_research.py
│   │   ├── reasoning.py
│   │   ├── fact_checker.py
│   │   └── responder.py
│   ├── cache/
│   │   └── semantic_cache.py    # L1/L2 bounded semantic cache
│   ├── data/
│   │   ├── generate_pdf.py      # Generates 6-section Enterprise Handbook PDF
│   │   └── seed_data.py         # Seeds SQLite tables & fallback docs
│   ├── llm/
│   │   └── gemini_client.py     # Async google-genai wrapper with retry/backoff
│   └── rag/
│       ├── chunker.py           # Boundary-aware overlapping text chunker
│       └── loader.py            # PDF (pypdf), Markdown & TXT loader
├── tests/
│   └── test_orchestrator.py     # Unit tests (parallelism, streaming, SQL guard, RAG, cache)
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## API access

Set `QUERY_API_KEY` to a unique, randomly generated secret of at least 32 characters and configure `DATABASE_URL` with the connected Neon database. Send `Authorization: Bearer <your-api-key>` with requests to `/api/query` and `/api/query/stream`, or enter the key in the browser form. The browser does not persist the key.

Both endpoints share a limit of 30 authenticated queries per 60 seconds across instances; adjust `QUERY_RATE_LIMIT` if needed. Requests exceeding the limit return HTTP 429 and a `Retry-After` header. Missing authentication or unavailable rate-limit storage fails closed. `/health` remains public. This shared-key limit does not throttle unauthenticated traffic; use an edge firewall for broader abuse protection.

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/DesignDread/MultiAgent.git
cd MultiAgent
pip install -r requirements.txt
```

### 2. Configure Gemini API Key
Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey), then create `.env` from `.env.example`:
```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=your_api_key_here
```

### 3. Run the Server
```bash
uvicorn app.main:app --reload
```
Open:
- **Interactive Streaming UI:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Tests
```bash
pytest -v
```

---

## Vercel deployment

The Vercel project uses the FastAPI preset and Python 3.12. Runtime dependencies are declared in `pyproject.toml`; keep them in sync with `requirements.txt`.

Set `GEMINI_API_KEY` in Vercel project settings for the environments you intend to use; do not commit it to Git.

On Vercel, the sample SQLite database and generated handbook use `/tmp/multiagent` because the application filesystem is read-only. These files and the in-memory cache are temporary and isolated per function instance; use an external persistent store for real enterprise data. The API currently has no authentication or rate limiting and should not be exposed publicly with sensitive data or a billable API key until those protections are added.

## API Endpoints

- `GET /` — Interactive browser UI with 1-click sample enterprise queries and live SSE streaming.
- `POST /api/query/stream` — Server-Sent Events (`metadata`, `token`, `done`, `error`) streaming endpoint.
- `POST /api/query` — Synchronous JSON endpoint returning the answer, `agents_used`, `fact_check`, and per-agent `latency_ms` breakdown.
- `GET /health` — Health check endpoint (`{"status": "ok"}`).

---

## Observed Latency (Gemini Free Tier)

- **Semantic Cache Hit:** `< 20 ms`
- **Single-Source Lookup (PDF RAG only):** `~5.5 s`
- **Full Multi-Agent Synthesis (Router + Parallel Docs & SQL + Reasoning + Fact-Check + Stream):** `~6.7 – 7.3 s` (parallel retrieval wall time `~1.2 – 1.5 s`)
