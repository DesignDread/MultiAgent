"""FastAPI entrypoint with lifespan management and router registration."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.data.seed_data import init_database
from app.orchestrator import orchestrator
from app.routes import health_router, query_router, ui_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_database()
    # Pre-warm document index & SQL schema so first user query has zero cold-start penalty
    try:
        await orchestrator.doc_agent._ensure_indexed()
        await orchestrator.sql_agent._get_schema()
    except Exception:
        pass
    yield
    await orchestrator.close()


app = FastAPI(
    title="Multi-Agent Enterprise Intelligence System",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(query_router)
app.include_router(ui_router)
