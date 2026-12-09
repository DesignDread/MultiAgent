"""Unit tests for parallel orchestration, caching, SQL safety, and streaming."""

import asyncio
import time

import pytest

from app.agents.doc_retriever import DocumentRetrievalAgent
from app.agents.sql_agent import SQLDatabaseAgent
from app.cache.semantic_cache import SemanticCache
from app.data.generate_pdf import ensure_enterprise_pdf
from app.data.seed_data import init_database
from app.llm.gemini_client import GeminiClient
from app.models import AgentResult, FactCheckResult, RouteDecision
from app.orchestrator import EnterpriseOrchestrator
from app.rag.chunker import chunk_text
from app.rag.loader import load_pdf_chunks


class _DummyLLM(GeminiClient):
    """Offline deterministic stub for testing without a live API key."""

    def __init__(self) -> None:
        super().__init__(api_key="test-key")

    async def embed_text(self, text: str) -> list[float]:
        return self._local_hash_embedding(text)


class _StubRouter:
    def __init__(self, decision: RouteDecision) -> None:
        self._decision = decision

    async def route(self, query: str) -> tuple[RouteDecision, float]:
        return self._decision, 5.0


class _SlowDocAgent:
    async def retrieve(self, query: str) -> AgentResult:
        await asyncio.sleep(0.15)
        return AgentResult(
            agent_name="DocumentRetrievalAgent",
            success=True,
            content="Doc evidence: Q3 cloud budget is $450,000.",
            sources=["Q3 Strategy Memo"],
            latency_ms=150.0,
        )


class _SlowSQLAgent:
    async def query(self, user_query: str) -> AgentResult:
        await asyncio.sleep(0.15)
        return AgentResult(
            agent_name="SQLDatabaseAgent",
            success=True,
            content="North America Q2-2026 revenue: $4,850,000.",
            sources=["SQLite:enterprise.db"],
            latency_ms=150.0,
        )


class _TimeoutWebAgent:
    async def search(self, query: str) -> AgentResult:
        await asyncio.sleep(10.0)  # Exceeds WEB_TIMEOUT
        return AgentResult(agent_name="WebResearchAgent", success=True, content="late")

    async def close(self) -> None:
        return None


class _StubReasoningAgent:
    async def synthesize(self, query: str, merged_context: str) -> AgentResult:
        return AgentResult(
            agent_name="ReasoningAgent",
            success=True,
            content="Synthesized: Q2 NA revenue ($4.85M) vs Q3 cloud budget ($450K).",
            latency_ms=10.0,
        )


class _StubFactChecker:
    async def verify(self, draft_analysis: str, evidence: str) -> tuple[FactCheckResult, float]:
        return (
            FactCheckResult(
                is_grounded=True,
                confidence_score=0.98,
                flagged_claims=[],
                verified_summary=draft_analysis,
            ),
            8.0,
        )


class _StubResponder:
    async def generate(self, query: str, context: str, sources: list[str]) -> str:
        return f"Answer based on {len(sources)} sources: {context}"

    async def stream(self, query: str, context: str, sources: list[str]):
        for word in ["Answer: ", context]:
            yield word


@pytest.mark.asyncio
async def test_parallel_fanout_and_cache_hit() -> None:
    llm = _DummyLLM()
    cache = SemanticCache(llm=llm)
    decision = RouteDecision(
        use_docs=True,
        use_sql=True,
        use_web=False,
        needs_reasoning=True,
        needs_fact_check=True,
    )
    orch = EnterpriseOrchestrator(
        cache=cache,
        router=_StubRouter(decision),
        doc_agent=_SlowDocAgent(),
        sql_agent=_SlowSQLAgent(),
        web_agent=_TimeoutWebAgent(),
        reasoning_agent=_StubReasoningAgent(),
        fact_checker=_StubFactChecker(),
        responder=_StubResponder(),
    )

    t0 = time.perf_counter()
    res1 = await orch.run("Compare Q2 revenue with Q3 cloud budget")
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert res1.cache_hit is False
    assert "DocumentRetrievalAgent" in res1.agents_used
    assert "SQLDatabaseAgent" in res1.agents_used
    assert "ReasoningAgent" in res1.agents_used
    assert "FactCheckingAgent" in res1.agents_used
    # Two 150ms agents ran in parallel, so total should be well under 300ms
    assert elapsed_ms < 280.0

    # Allow background cache task to complete
    await asyncio.sleep(0.02)

    res2 = await orch.run("Compare Q2 revenue with Q3 cloud budget")
    assert res2.cache_hit is True
    assert res2.agents_used == ["SemanticCache"]


@pytest.mark.asyncio
async def test_streaming_events() -> None:
    llm = _DummyLLM()
    cache = SemanticCache(llm=llm)
    decision = RouteDecision(
        use_docs=True,
        use_sql=False,
        use_web=False,
        needs_reasoning=False,
        needs_fact_check=False,
    )
    orch = EnterpriseOrchestrator(
        cache=cache,
        router=_StubRouter(decision),
        doc_agent=_SlowDocAgent(),
        sql_agent=_SlowSQLAgent(),
        web_agent=_TimeoutWebAgent(),
        reasoning_agent=_StubReasoningAgent(),
        fact_checker=_StubFactChecker(),
        responder=_StubResponder(),
    )

    events = [ev async for ev in orch.stream("What is the Q3 cloud budget?")]
    event_types = [e["event"] for e in events]
    assert event_types[0] == "metadata"
    assert "token" in event_types
    assert event_types[-1] == "done"


def test_sql_read_only_guard() -> None:
    with pytest.raises(ValueError):
        SQLDatabaseAgent._validate_read_only("DROP TABLE departments")
    with pytest.raises(ValueError):
        SQLDatabaseAgent._validate_read_only("DELETE FROM sales_revenue WHERE id=1")
    safe = SQLDatabaseAgent._validate_read_only("SELECT name FROM departments")
    assert safe.endswith("LIMIT 50")


@pytest.mark.asyncio
async def test_seed_and_doc_retrieval(tmp_path) -> None:
    db_file = tmp_path / "test_ent.db"
    await init_database(str(db_file))
    assert db_file.exists()

    doc_agent = DocumentRetrievalAgent(docs_dir=str(tmp_path / "empty_docs"), llm=_DummyLLM())
    res = await doc_agent.retrieve("remote work policy stipend")
    assert res.success is True
    assert "$1,200" in res.content
    assert any("Remote Work" in s for s in res.sources)


@pytest.mark.asyncio
async def test_pdf_generation_chunking_and_rag(tmp_path) -> None:
    pdf_path = tmp_path / "docs" / "handbook.pdf"
    ensure_enterprise_pdf(str(pdf_path))
    assert pdf_path.exists()

    chunks = load_pdf_chunks(pdf_path, chunk_size=400, chunk_overlap=80)
    assert len(chunks) >= 6
    assert any(c.page and c.page >= 2 for c in chunks)

    doc_agent = DocumentRetrievalAgent(docs_dir=str(pdf_path.parent), llm=_DummyLLM())
    res = await doc_agent.retrieve("Recovery Time Objective RTO RPO SLA downtime")
    assert res.success is True
    assert "RTO" in res.content or "99.95%" in res.content


def test_chunker_overlap_and_validation() -> None:
    text = "First sentence here. Second sentence follows. Third sentence is longer for testing. Fourth sentence ends."
    chunks = chunk_text(text, source="test.txt", title="Test", chunk_size=60, chunk_overlap=20)
    assert len(chunks) >= 2
    with pytest.raises(ValueError):
        chunk_text(text, source="test.txt", title="Test", chunk_size=50, chunk_overlap=50)


@pytest.mark.asyncio
async def test_semantic_cache_eviction() -> None:
    cache = SemanticCache(llm=_DummyLLM(), max_entries=2)
    await cache.set("query one", "answer one")
    await cache.set("query two", "answer two")
    await cache.set("query three", "answer three")
    assert await cache.get("query one") is None
    assert await cache.get("query three") == "answer three"
