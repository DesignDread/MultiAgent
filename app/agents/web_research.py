"""3. Web Research Agent: low-latency async HTTP search with connection pooling."""

import time
import httpx

from app.models import AgentResult


class WebResearchAgent:
    """Async web research agent using pooled httpx connections (no API key required)."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=2.0,
            headers={"User-Agent": "EnterpriseMultiAgent/1.0"},
        )

    async def search(self, query: str) -> AgentResult:
        t0 = time.perf_counter()
        snippets: list[str] = []
        sources: list[str] = []
        try:
            # Fast DuckDuckGo Instant Answer JSON API
            ddg_resp = await self._client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            )
            if ddg_resp.status_code == 200:
                data = ddg_resp.json()
                if abstract := data.get("AbstractText"):
                    snippets.append(abstract)
                    if url := data.get("AbstractURL"):
                        sources.append(url)
                for topic in data.get("RelatedTopics", [])[:3]:
                    if isinstance(topic, dict) and topic.get("Text"):
                        snippets.append(topic["Text"])
                        if topic.get("FirstURL"):
                            sources.append(topic["FirstURL"])

            content = "\n".join(snippets) if snippets else "No live web snippets matched."
            return AgentResult(
                agent_name="WebResearchAgent",
                success=True,
                content=content,
                sources=sources,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return AgentResult(
                agent_name="WebResearchAgent",
                success=False,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

    async def close(self) -> None:
        await self._client.aclose()
