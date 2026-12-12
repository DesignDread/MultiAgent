"""Health check routes."""

from fastapi import APIRouter

from app.controllers.health_controller import get_health_status

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return await get_health_status()
