"""Controller for query execution and SSE streaming."""

import json
from collections.abc import AsyncIterator

from fastapi import HTTPException
from sse_starlette.sse import EventSourceResponse

from app.llm.gemini_client import GeminiQuotaError
from app.models import QueryRequest, QueryResponse
from app.orchestrator import orchestrator


async def handle_query_sync(req: QueryRequest) -> QueryResponse:
    """Execute a synchronous multi-agent query."""
    try:
        return await orchestrator.run(req.query)
    except GeminiQuotaError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def handle_query_stream(req: QueryRequest) -> EventSourceResponse:
    """Stream multi-agent query events over Server-Sent Events."""

    async def event_generator() -> AsyncIterator[dict[str, str]]:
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
