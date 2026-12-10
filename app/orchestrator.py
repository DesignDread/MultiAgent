"""Low-latency async orchestrator for the 6-agent Enterprise Intelligence System."""

import asyncio
from collections.abc import AsyncGenerator
import time

from app.agents.doc_retriever import DocumentRetrievalAgent
from app.agents.fact_checker import FactCheckingAgent
from app.agents.reasoning import ReasoningAgent
from app.agents.responder import ResponseGenerationAgent
from app.agents.router import RouterAgent
from app.agents.sql_agent import SQLDatabaseAgent
from app.agents.web_research import WebResearchAgent
from app.cache.semantic_cache import SemanticCache, semantic_cache
from app.config import settings
from app.llm.gemini_client import GeminiQuotaError
from app.models import AgentResult, FactCheckResult, QueryResponse, RouteDecision


class EnterpriseOrchestrator:
    """Coordinates parallel fan-out, conditional reasoning/fact-checking, and streaming."""

    def __init__(
        self,
        cache: SemanticCache = semantic_cache,
        router: RouterAgent | None = None,
        doc_agent: DocumentRetrievalAgent | None = None,
        sql_agent: SQLDatabaseAgent | None = None,
        web_agent: WebResearchAgent | None = None,
        reasoning_agent: ReasoningAgent | None = None,
        fact_checker: FactCheckingAgent | None = None,
        responder: ResponseGenerationAgent | None = None,
    ) -> None:
        self.cache = cache
        self.router = router or RouterAgent()
        self.doc_agent = doc_agent or DocumentRetrievalAgent()
        self.sql_agent = sql_agent or SQLDatabaseAgent()
        self.web_agent = web_agent or WebResearchAgent()
        self.reasoning_agent = reasoning_agent or ReasoningAgent()
        self.fact_checker = fact_checker or FactCheckingAgent()
        self.responder = responder or ResponseGenerationAgent()
        self._bg_tasks: set[asyncio.Task[None]] = set()

    async def _run_parallel_retrieval(
        self, query: str, route: RouteDecision
    ) -> tuple[str, list[str], list[str], dict[str, float]]:
        """Execute active retrieval agents concurrently with strict per-agent timeouts."""
        coroutines: list[tuple[str, asyncio.Future[AgentResult] | asyncio.Coroutine]] = []

        if route.use_docs:
            coroutines.append(
                ("docs", asyncio.wait_for(self.doc_agent.retrieve(query), timeout=settings.doc_timeout))
            )
        if route.use_sql:
            coroutines.append(
                ("sql", asyncio.wait_for(self.sql_agent.query(query), timeout=settings.sql_timeout))
            )
        if route.use_web:
            coroutines.append(
                ("web", asyncio.wait_for(self.web_agent.search(query), timeout=settings.web_timeout))
            )

        if not coroutines:
            return "", [], [], {}

        names = [name for name, _ in coroutines]
        raw_results = await asyncio.gather(*(coro for _, coro in coroutines), return_exceptions=True)

        context_parts: list[str] = []
        sources: list[str] = []
        agents_used: list[str] = []
        latencies: dict[str, float] = {}

        for name, res in zip(names, raw_results):
            if isinstance(res, GeminiQuotaError):
                raise res
            if isinstance(res, BaseException):
                latencies[f"retrieval_{name}_error_ms"] = 0.0
                continue
            latencies[res.agent_name] = round(res.latency_ms, 2)
            if res.success and res.content:
                agents_used.append(res.agent_name)
                context_parts.append(f"=== {res.agent_name} ===\n{res.content}")
                sources.extend(res.sources)

        return "\n\n".join(context_parts), sources, agents_used, latencies

    async def _prepare_context(
        self, query: str
    ) -> tuple[RouteDecision, str, list[str], list[str], FactCheckResult | None, dict[str, float]]:
        latencies: dict[str, float] = {}

        # 1. Fast Intent Routing
        route, router_ms = await self.router.route(query)
        latencies["RouterAgent"] = round(router_ms, 2)

        # 2. Parallel Fan-Out (Docs + SQL + Web)
        t_ret = time.perf_counter()
        merged_context, sources, agents_used, ret_latencies = await self._run_parallel_retrieval(
            query, route
        )
        latencies["parallel_retrieval_wall_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)
        latencies.update(ret_latencies)

        if not merged_context:
            merged_context = "No specific internal or external records matched the query."

        # 3. Conditional Reasoning + Fact-Checking
        fact_check_result: FactCheckResult | None = None
        final_context = merged_context

        if route.needs_reasoning:
            try:
                reasoning_res = await asyncio.wait_for(
                    self.reasoning_agent.synthesize(query, merged_context),
                    timeout=settings.reasoning_timeout,
                )
                latencies["ReasoningAgent"] = round(reasoning_res.latency_ms, 2)
                if reasoning_res.success and reasoning_res.content:
                    agents_used.append("ReasoningAgent")
                    final_context = reasoning_res.content
            except TimeoutError:
                latencies["ReasoningAgent_timeout"] = settings.reasoning_timeout * 1000

        if route.needs_fact_check:
            try:
                fc_res, fc_ms = await asyncio.wait_for(
                    self.fact_checker.verify(final_context, merged_context),
                    timeout=settings.fact_check_timeout,
                )
                latencies["FactCheckingAgent"] = round(fc_ms, 2)
                agents_used.append("FactCheckingAgent")
                fact_check_result = fc_res
                if fc_res.verified_summary:
                    final_context = fc_res.verified_summary
            except TimeoutError:
                latencies["FactCheckingAgent_timeout"] = settings.fact_check_timeout * 1000

        return route, final_context, sources, agents_used, fact_check_result, latencies

    def _schedule_cache_write(self, query: str, answer: str) -> None:
        task = asyncio.create_task(self.cache.set(query, answer))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def run(self, query: str) -> QueryResponse:
        """Execute the pipeline and return a complete JSON response with latency telemetry."""
        t0 = time.perf_counter()

        # L1/L2 Semantic Cache Check
        t_cache = time.perf_counter()
        cached = await self.cache.get(query)
        cache_ms = round((time.perf_counter() - t_cache) * 1000, 2)
        if cached is not None:
            return QueryResponse(
                query=query,
                answer=cached,
                cache_hit=True,
                agents_used=["SemanticCache"],
                latency_ms={"SemanticCache": cache_ms},
                total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        route, final_context, sources, agents_used, fact_check, latencies = (
            await self._prepare_context(query)
        )
        latencies["SemanticCache_miss"] = cache_ms

        t_resp = time.perf_counter()
        answer = await self.responder.generate(query, final_context, sources)
        latencies["ResponseGenerationAgent"] = round((time.perf_counter() - t_resp) * 1000, 2)
        agents_used.append("ResponseGenerationAgent")

        self._schedule_cache_write(query, answer)

        return QueryResponse(
            query=query,
            answer=answer,
            cache_hit=False,
            route=route,
            agents_used=agents_used,
            fact_check=fact_check,
            latency_ms=latencies,
            total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    async def stream(self, query: str) -> AsyncGenerator[dict, None]:
        """Stream SSE events: metadata first or tokens immediately on cache hit."""
        t0 = time.perf_counter()

        cached = await self.cache.get(query)
        if cached is not None:
            yield {
                "event": "metadata",
                "data": {
                    "cache_hit": True,
                    "agents_used": ["SemanticCache"],
                    "latency_ms": {"SemanticCache": round((time.perf_counter() - t0) * 1000, 2)},
                },
            }
            yield {"event": "token", "data": {"text": cached}}
            yield {"event": "done", "data": {"total_latency_ms": round((time.perf_counter() - t0) * 1000, 2)}}
            return

        route, final_context, sources, agents_used, fact_check, latencies = (
            await self._prepare_context(query)
        )
        yield {
            "event": "metadata",
            "data": {
                "cache_hit": False,
                "route": route.model_dump(),
                "agents_used": [*agents_used, "ResponseGenerationAgent"],
                "fact_check": fact_check.model_dump() if fact_check else None,
                "pre_stream_latency_ms": latencies,
            },
        }

        chunks: list[str] = []
        async for token in self.responder.stream(query, final_context, sources):
            chunks.append(token)
            yield {"event": "token", "data": {"text": token}}

        full_answer = "".join(chunks)
        self._schedule_cache_write(query, full_answer)

        yield {
            "event": "done",
            "data": {"total_latency_ms": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def close(self) -> None:
        await self.web_agent.close()


orchestrator = EnterpriseOrchestrator()
