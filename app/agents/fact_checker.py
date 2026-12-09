"""5. Fact-Checking Agent: fast structured groundedness verification."""

import time

from app.config import settings
from app.llm.gemini_client import GeminiClient, gemini_client
from app.models import FactCheckResult

FACT_CHECK_SYSTEM_PROMPT = """You are a strict Enterprise Fact-Checking Agent.
Audit the Draft Analysis against the Raw Evidence:
- Verify every number, percentage, policy rule, and entity name.
- List any unsupported or extrapolated statements in flagged_claims.
- Set is_grounded=True only if all key claims are directly supported.
- Produce a concise verified_summary containing ONLY 100% evidence-backed facts."""


class FactCheckingAgent:
    """Verifies draft reasoning against retrieved evidence using fast structured output."""

    def __init__(self, llm: GeminiClient = gemini_client) -> None:
        self._llm = llm

    async def verify(self, draft_analysis: str, evidence: str) -> tuple[FactCheckResult, float]:
        t0 = time.perf_counter()
        prompt = (
            f"Raw Evidence:\n{evidence}\n\n"
            f"Draft Analysis:\n{draft_analysis}\n\n"
            "Verify every claim in the draft analysis against the raw evidence."
        )
        result = await self._llm.generate_json(
            prompt=prompt,
            schema=FactCheckResult,
            model=settings.fast_model,
            system_instruction=FACT_CHECK_SYSTEM_PROMPT,
            temperature=0.0,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        return result, latency_ms
