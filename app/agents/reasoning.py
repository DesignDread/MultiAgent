"""4. Reasoning Agent: synthesizes multi-source evidence when complex analysis is needed."""

import time

from app.config import settings
from app.llm.gemini_client import GeminiClient, GeminiQuotaError, gemini_client
from app.models import AgentResult

REASONING_SYSTEM_PROMPT = """You are an Enterprise Reasoning Agent.
Synthesize the retrieved evidence (PDF/doc chunks, SQL rows, and web snippets) into a clear, structured analysis:
1. Direct Answer / Key Finding
2. Supporting Quantitative & Policy Evidence (cite exact numbers, tables, and document pages)
3. Gaps or Risks (state explicitly if any requested metric is missing from the evidence)
Never invent numbers or facts not present in the evidence."""


class ReasoningAgent:
    """Performs multi-source synthesis and analytical reasoning."""

    def __init__(self, llm: GeminiClient = gemini_client) -> None:
        self._llm = llm

    async def synthesize(self, query: str, merged_context: str) -> AgentResult:
        t0 = time.perf_counter()
        try:
            prompt = (
                f"User Question: {query}\n\n"
                f"Retrieved Evidence:\n{merged_context}\n\n"
                "Provide a structured, concise analytical synthesis."
            )
            analysis = await self._llm.generate_text(
                prompt=prompt,
                model=settings.reasoning_model,
                system_instruction=REASONING_SYSTEM_PROMPT,
                temperature=0.1,
            )
            return AgentResult(
                agent_name="ReasoningAgent",
                success=True,
                content=analysis,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except GeminiQuotaError:
            raise
        except Exception as exc:
            return AgentResult(
                agent_name="ReasoningAgent",
                success=False,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
