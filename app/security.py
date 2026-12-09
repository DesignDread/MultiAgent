"""Server-side bearer authentication and shared query rate limiting."""

import asyncio
import hmac
import logging
import math

import asyncpg
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


async def get_rate_limit_pool(request: Request) -> asyncpg.Pool:
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="Rate limiting is not configured.")
    app = request.app
    if not hasattr(app.state, "rate_limit_lock"):
        app.state.rate_limit_lock = asyncio.Lock()
    async with app.state.rate_limit_lock:
        if getattr(app.state, "rate_limit_pool", None) is None:
            app.state.rate_limit_pool = await asyncpg.create_pool(
                dsn=settings.database_url, min_size=1, max_size=5, command_timeout=5
            )
        return app.state.rate_limit_pool


async def authorize_query(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> None:
    configured_key = settings.query_api_key
    if len(configured_key) < 32:
        raise HTTPException(status_code=503, detail="API authentication is not configured.")
    if (
        credentials is None
        or len(credentials.credentials) > 1024
        or not hmac.compare_digest(credentials.credentials.encode(), configured_key.encode())
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        pool = await get_rate_limit_pool(request)
        row = await pool.fetchrow(
            """
            INSERT INTO public.multiagent_rate_limit (bucket_key, window_start, hits)
            VALUES ($1, statement_timestamp(), 1)
            ON CONFLICT (bucket_key) DO UPDATE SET
                window_start = CASE
                    WHEN multiagent_rate_limit.window_start <= statement_timestamp() - interval '60 seconds'
                    THEN statement_timestamp() ELSE multiagent_rate_limit.window_start END,
                hits = CASE
                    WHEN multiagent_rate_limit.window_start <= statement_timestamp() - interval '60 seconds'
                    THEN 1 ELSE LEAST(multiagent_rate_limit.hits + 1, $2 + 1) END
            RETURNING hits, GREATEST(1, CEIL(EXTRACT(EPOCH FROM
                window_start + interval '60 seconds' - statement_timestamp()))) AS retry_after
            """,
            "queries",
            settings.query_rate_limit,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Query rate limit database unavailable")
        raise HTTPException(status_code=503, detail="Rate limiting is temporarily unavailable.") from None

    if row["hits"] > settings.query_rate_limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Query rate limit exceeded.",
            headers={"Retry-After": str(math.ceil(row["retry_after"]))},
        )
