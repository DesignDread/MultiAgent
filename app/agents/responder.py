"""6. Response Generation Agent: streams final executive response for lowest TTFT."""

from collections.abc import AsyncGenerator

from app.config import settings
from app.llm.gemini_client import GeminiClient, gemini_client

RESPONDER_SYSTEM_PROMPT = """You are the Enterprise Response Generation Agent.
Deliver a crisp, executive-ready response grounded strictly in the Verified Context:
- Lead with the direct answer in 1-2 sentences.
- Use bullet points for key numbers, metrics, or policy rules.
- Cite exact sources (e.g., handbook page or SQLite table) at the end.
- Never fabricate data; if something is missing, state it clearly."""


class ResponseGenerationAgent:
    """Generates or streams the final user-facing response."""

    def __init__(self, llm: GeminiClient = gemini_client) -> None:
        self._llm = llm

    def _build_prompt(self, query: str, context: str, sources: list[str]) -> str:
        src_str = ", ".join(dict.fromkeys(sources)) if sources else "Internal Enterprise Knowledge"
        return (
            f"User Question: {query}\n\n"
            f"Verified Context:\n{context}\n\n"
            f"Sources: {src_str}\n\n"
            "Write the final response:"
        )

    async def stream(
        self, query: str, context: str, sources: list[str]
    ) -> AsyncGenerator[str, None]:
        prompt = self._build_prompt(query, context, sources)
        async for token in self._llm.stream_text(
            prompt=prompt,
            model=settings.fast_model,
            system_instruction=RESPONDER_SYSTEM_PROMPT,
            temperature=0.2,
        ):
            yield token

    async def generate(self, query: str, context: str, sources: list[str]) -> str:
        prompt = self._build_prompt(query, context, sources)
        return await self._llm.generate_text(
            prompt=prompt,
            model=settings.fast_model,
            system_instruction=RESPONDER_SYSTEM_PROMPT,
            temperature=0.2,
        )
