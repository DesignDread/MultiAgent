from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import app
from app.security import get_rate_limit_pool


@pytest_asyncio.fixture
async def client(monkeypatch):
    monkeypatch.setattr(settings, "query_api_key", "a" * 40)
    monkeypatch.setattr(settings, "query_rate_limit", 2)
    pool = AsyncMock()
    pool.fetchrow.return_value = {"hits": 1, "retry_after": 60}
    app.dependency_overrides.clear()
    monkeypatch.setattr("app.security.get_rate_limit_pool", AsyncMock(return_value=pool))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as session:
        yield session, pool
    app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/query", "/api/query/stream"])
async def test_queries_require_bearer_authentication(client, path):
    session, pool = client
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        response = await session.post(path, json={"query": "hello"}, headers=headers)
        assert response.status_code == 401
    pool.fetchrow.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/query", "/api/query/stream"])
async def test_queries_reject_exhausted_shared_limit(client, path):
    session, pool = client
    pool.fetchrow.return_value = {"hits": 3, "retry_after": 12}
    response = await session.post(path, json={"query": "hello"}, headers={"Authorization": "Bearer " + "a" * 40})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "12"


@pytest.mark.asyncio
async def test_query_permitted_after_authentication(client, monkeypatch):
    session, pool = client
    mock_run = AsyncMock(return_value={"query": "hello", "answer": "Authorized answer"})
    monkeypatch.setattr("app.main.orchestrator.run", mock_run)
    response = await session.post("/api/query", json={"query": "hello"}, headers={"Authorization": "Bearer " + "a" * 40})
    assert response.status_code == 200
    assert response.json()["answer"] == "Authorized answer"
    pool.fetchrow.assert_awaited_once()
    mock_run.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_configuration_and_database_fail_closed(client, monkeypatch):
    session, pool = client
    monkeypatch.setattr(settings, "query_api_key", "")
    response = await session.post("/api/query", json={"query": "hello"})
    assert response.status_code == 503
    monkeypatch.setattr(settings, "query_api_key", "a" * 40)
    pool.fetchrow.side_effect = RuntimeError("database down")
    response = await session.post("/api/query", json={"query": "hello"}, headers={"Authorization": "Bearer " + "a" * 40})
    assert response.status_code == 503
    assert (await session.get("/health")).status_code == 200
