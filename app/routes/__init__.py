"""Route definitions for the FastAPI application."""

from app.routes.health import router as health_router
from app.routes.query import router as query_router
from app.routes.ui import router as ui_router

__all__ = ["health_router", "query_router", "ui_router"]
