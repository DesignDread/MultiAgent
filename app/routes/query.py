"""Query API routes."""

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.controllers.query_controller import handle_query_stream, handle_query_sync
from app.models import QueryRequest, QueryResponse

router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_sync(req: QueryRequest) -> QueryResponse:
    return await handle_query_sync(req)


@router.post("/query/stream")
async def query_stream(req: QueryRequest) -> EventSourceResponse:
    return await handle_query_stream(req)
