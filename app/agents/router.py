"""Fast Intent Router: decides which agents to activate so unused agents add 0ms."""

import time

from app.config import settings
from app.llm.gemini_client import GeminiClient, gemini_client
from app.models import RouteDecision

ROUTER_SYSTEM_PROMPT = """You are a low-latency Enterprise Query Router. Select ONLY the minimum agents required:
- use_docs: True for policies, OKRs, strategy memos, FinOps, SLAs, security standards, travel/L&D rules.
- use_sql: True for quantitative metrics: budgets, headcount, regional sales revenue, deals closed, project status/spend.
- use_web: True ONLY for external/public market trends, competitors, or general world knowledge.
- needs_reasoning: True ONLY for multi-source synthesis, comparisons, or strategic recommendations. False for direct lookups.
- needs_fact_check: True when needs_reasoning is True or combining multiple sources; False for simple lookups.
Keep rationale to one short sentence."""


class RouterAgent:
    """Classifies user intent using Gemini structured output."""

    def __init__(self, llm: GeminiClient = gemini_client) -> None:
        self._llm = llm

    async def route(self, query: str) -> tuple[RouteDecision, float]:
        t0 = time.perf_counter()
        decision = await self._llm.generate_json(
            prompt=f"Query: {query}",
            schema=RouteDecision,
            model=settings.fast_model,
            system_instruction=ROUTER_SYSTEM_PROMPT,
            temperature=0.0,
        )
        # Ensure at least one retrieval source if all are False
        if not (decision.use_docs or decision.use_sql or decision.use_web):
            decision.use_docs = True
        latency_ms = (time.perf_counter() - t0) * 1000
        return decision, latency_ms
