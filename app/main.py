"""FastAPI entrypoint with SSE streaming and minimal interactive test UI."""

from contextlib import asynccontextmanager
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from app.data.seed_data import init_database
from app.llm.gemini_client import GeminiQuotaError
from app.models import QueryResponse
from app.orchestrator import orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_database()
    # Pre-warm document index & SQL schema so first user query has zero cold-start penalty
    try:
        await orchestrator.doc_agent._ensure_indexed()
        await orchestrator.sql_agent._get_schema()
    except Exception:
        pass
    yield
    await orchestrator.close()


app = FastAPI(
    title="Multi-Agent Enterprise Intelligence System",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)

    @field_validator("query")
    @classmethod
    def strip_and_validate(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return cleaned


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/query", response_model=QueryResponse)
async def query_sync(req: QueryRequest) -> QueryResponse:
    try:
        return await orchestrator.run(req.query)
    except GeminiQuotaError as exc:
        raise HTTPException(
            status_code=429, detail=str(exc), headers={"Retry-After": str(exc.retry_after)}
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/query/stream")
async def query_stream(req: QueryRequest) -> EventSourceResponse:
    async def event_generator():
        try:
            async for event in orchestrator.stream(req.query):
                yield {
                    "event": event["event"],
                    "data": json.dumps(event["data"]),
                }
        except GeminiQuotaError as exc:
            yield {
                "event": "error",
                "data": json.dumps({"error": str(exc), "retry_after": exc.retry_after}),
            }
        except Exception as exc:
            yield {
                "event": "error",
                "data": json.dumps({"error": str(exc)}),
            }

    return EventSourceResponse(event_generator())


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Enterprise Multi-Agent Intelligence</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
    p.sub { color: #94a3b8; margin-top: 0; }
    form { display: flex; gap: 8px; margin: 16px 0; }
    input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 1rem; }
    button { padding: 10px 18px; border-radius: 8px; border: 0; background: #3b82f6; color: white; font-weight: 600; cursor: pointer; }
    button:hover { background: #2563eb; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .chip { font-size: 0.8rem; padding: 6px 10px; border-radius: 999px; background: #1e293b; border: 1px solid #334155; color: #cbd5e1; cursor: pointer; }
    .chip:hover { background: #334155; color: #fff; }
    .meta { font-size: 0.85rem; color: #94a3b8; background: #1e293b; padding: 10px; border-radius: 8px; margin-bottom: 12px; white-space: pre-wrap; }
    .answer { background: #1e293b; padding: 16px; border-radius: 8px; line-height: 1.6; white-space: pre-wrap; min-height: 120px; }
  </style>
</head>
<body>
  <h1>Multi-Agent Enterprise Intelligence (Gemini)</h1>
  <p class="sub">Chunked PDF RAG + Read-Only SQL + Web Research + Reasoning + Fact-Checking</p>
  <form id="qform">
    <input id="qinput" aria-label="Enterprise question" placeholder="Ask an enterprise question..." required />
    <button type="submit">Ask</button>
  </form>
  <div class="chips">
    <button type="button" class="chip" data-q="What are our hybrid work days, home office stipend, and L&D allowance?">PDF RAG: Hybrid Work & Stipend</button>
    <button type="button" class="chip" data-q="Which project is At Risk and what is total Q2-2026 sales revenue across all regions?">SQL: Projects & Q2 Revenue</button>
    <button type="button" class="chip" data-q="What was North America sales revenue in Q2-2026?">North America Q2 Revenue</button>
    <button type="button" class="chip" data-q="What was the average deal size in North America in Q2-2026?">North America Q2 Deal Size</button>
    <button type="button" class="chip" data-q="What is the Q3 strategy target for North America sales revenue?">Q3 Revenue Target</button>
    <button type="button" class="chip" data-q="What is the Q3 strategy target for North America average deal size?">Q3 Deal Size Target</button>
    <button type="button" class="chip" data-q="What is our Tier-1 API uptime SLA, Sev-1 response timeline, and RTO/RPO?">PDF RAG: SLA & Incident Playbook</button>
  </div>
  <div id="meta" class="meta" hidden></div>
  <div id="answer" class="answer">Response will stream here...</div>
  <script>
    const form = document.getElementById('qform');
    const input = document.getElementById('qinput');
    const metaEl = document.getElementById('meta');
    const ansEl = document.getElementById('answer');
    const queryButtons = document.querySelectorAll('#qform button, .chip');
    let retryUntil = 0;

    function startCooldown(seconds) {
      retryUntil = Date.now() + seconds * 1000;
      queryButtons.forEach(button => { button.disabled = true; });
      const update = () => {
        const remaining = Math.max(0, Math.ceil((retryUntil - Date.now()) / 1000));
        metaEl.textContent = remaining ? `Retry available in ${remaining} seconds.` : 'You can retry your question now.';
        if (!remaining) {
          clearInterval(timer);
          queryButtons.forEach(button => { button.disabled = false; });
        }
      };
      const timer = setInterval(update, 1000);
      update();
    }

    document.querySelectorAll('.chip').forEach(btn => {
      btn.addEventListener('click', () => {
        input.value = btn.dataset.q;
        form.requestSubmit();
      });
    });

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (Date.now() < retryUntil) return;
      ansEl.textContent = '';
      metaEl.hidden = false;
      metaEl.textContent = 'Routing & running agents in parallel...';

      const res = await fetch('/api/query/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: input.value })
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\\r\\n/g, '\\n');
        const events = buffer.split('\\n\\n');
        buffer = events.pop() || '';
        for (const raw of events) {
          const lines = raw.split('\\n');
          let evt = 'message', data = '';
          for (const l of lines) {
            if (l.startsWith('event:')) evt = l.slice(6).trim();
            if (l.startsWith('data:')) data += l.slice(5).trim();
          }
          if (!data) continue;
          const parsed = JSON.parse(data);
          if (evt === 'metadata') metaEl.textContent = JSON.stringify(parsed, null, 2);
          else if (evt === 'token') ansEl.textContent += parsed.text;
          else if (evt === 'done') metaEl.textContent += '\\nTotal Latency: ' + parsed.total_latency_ms + ' ms';
          else if (evt === 'error') {
            ansEl.textContent = 'Error: ' + parsed.error;
            if (parsed.retry_after > 0) startCooldown(parsed.retry_after);
          }
        }
      }
    });
  </script>
</body>
</html>"""
