"""Regression tests for provider quota handling without live API calls."""

import json

import httpx
import pytest
from google.genai.errors import ClientError

from app.agents.reasoning import ReasoningAgent
from app.agents.sql_agent import SQLDatabaseAgent
from app.llm.gemini_client import GeminiClient, GeminiQuotaError
from app.main import app, orchestrator
from app.models import RouteDecision
from app.orchestrator import EnterpriseOrchestrator


def quota_error(delay: str = "59s") -> ClientError:
    return ClientError(429, {"error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}],
    }})


@pytest.mark.asyncio
async def test_long_quota_delay_fails_once_without_early_retry():
    attempts = 0

    async def call():
        nonlocal attempts
        attempts += 1
        raise quota_error()

    with pytest.raises(GeminiQuotaError) as caught:
        await GeminiClient(api_key="test")._with_retry(call)
    assert attempts == 1
    assert caught.value.retry_after == 59
    assert "retry in 59 seconds" in str(caught.value)


@pytest.mark.asyncio
async def test_short_quota_delay_is_respected(monkeypatch):
    attempts = 0
    waits = []

    async def sleep(delay):
        waits.append(delay)

    async def call():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise quota_error("1.5s")
        return "ok"

    monkeypatch.setattr("app.llm.gemini_client.asyncio.sleep", sleep)
    assert await GeminiClient(api_key="test")._with_retry(call) == "ok"
    assert waits == [1.5]
    assert attempts == 2


@pytest.mark.asyncio
async def test_failed_sql_and_reasoning_propagate_quota():
    class QuotaLLM:
        async def generate_json(self, **kwargs):
            raise GeminiQuotaError(59)

        async def generate_text(self, **kwargs):
            raise GeminiQuotaError(59)

    sql = SQLDatabaseAgent(llm=QuotaLLM())
    sql._cached_schema = "test schema"
    with pytest.raises(GeminiQuotaError):
        await sql.query("revenue")
    with pytest.raises(GeminiQuotaError):
        await ReasoningAgent(llm=QuotaLLM()).synthesize("question", "evidence")


@pytest.mark.asyncio
async def test_parallel_retrieval_does_not_silently_drop_quota():
    class QuotaSQL:
        async def query(self, query):
            raise GeminiQuotaError(59)

    orch = EnterpriseOrchestrator(sql_agent=QuotaSQL())
    with pytest.raises(GeminiQuotaError):
        await orch._run_parallel_retrieval(
            "revenue",
            RouteDecision(use_docs=False, use_sql=True, use_web=False, needs_reasoning=False, needs_fact_check=False),
        )


@pytest.mark.asyncio
async def test_api_exposes_retry_after_without_raw_provider_payload(monkeypatch):
    async def fail_run(query):
        raise GeminiQuotaError(59)

    async def fail_stream(query):
        raise GeminiQuotaError(59)
        yield

    monkeypatch.setattr(orchestrator, "run", fail_run)
    monkeypatch.setattr(orchestrator, "stream", fail_stream)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/query", json={"query": "sales revenue"})
        assert response.status_code == 429
        assert response.headers["retry-after"] == "59"
        assert "retry in 59 seconds" in response.json()["detail"]

        response = await client.post("/api/query/stream", json={"query": "sales revenue"})
        assert response.status_code == 200
        data = next(line[6:] for line in response.text.splitlines() if line.startswith("data: "))
        payload = json.loads(data)
        assert payload["retry_after"] == 59
        assert "retry in 59 seconds" in payload["error"]
        assert "RESOURCE_EXHAUSTED" not in response.text
