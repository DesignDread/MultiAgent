"""Controller for health check endpoints."""


async def get_health_status() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}
