"""2. SQL Database Agent: schema-cached, read-only Text-to-SQL with async execution."""

import re
import time
import aiosqlite
from pydantic import BaseModel, Field

from app.config import settings
from app.llm.gemini_client import GeminiClient, GeminiQuotaError, gemini_client
from app.models import AgentResult

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


class _SQLQueryPlan(BaseModel):
    sql: str = Field(description="A single valid SQLite SELECT query with LIMIT <= 50.")


class SQLDatabaseAgent:
    """Generates and executes read-only SQLite queries with cached schema."""

    def __init__(
        self,
        db_path: str = settings.db_path,
        llm: GeminiClient = gemini_client,
    ) -> None:
        self._db_path = db_path
        self._llm = llm
        self._cached_schema: str | None = None

    async def _get_schema(self) -> str:
        if self._cached_schema is not None:
            return self._cached_schema
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
            )
            rows = await cursor.fetchall()
        self._cached_schema = "\n".join(f"-- Table: {name}\n{ddl};" for name, ddl in rows)
        return self._cached_schema

    @staticmethod
    def _validate_read_only(sql: str) -> str:
        cleaned = sql.strip().rstrip(";")
        if not cleaned.upper().startswith("SELECT"):
            raise ValueError("Only SELECT queries are permitted.")
        if FORBIDDEN_SQL.search(cleaned):
            raise ValueError("Forbidden SQL keyword detected.")
        if "LIMIT" not in cleaned.upper():
            cleaned = f"{cleaned} LIMIT 50"
        return cleaned

    async def query(self, user_query: str) -> AgentResult:
        t0 = time.perf_counter()
        try:
            schema = await self._get_schema()
            prompt = (
                f"SQLite Schema:\n{schema}\n\n"
                f"User Question: {user_query}\n"
                "Generate a single fast, read-only SQLite SELECT query to answer the question. "
                "Use LIKE '%...%' for partial text matches (e.g. quarter LIKE 'Q2%' since quarters are stored as 'Q2-2026')."
            )
            plan = await self._llm.generate_json(
                prompt=prompt,
                schema=_SQLQueryPlan,
                model=settings.fast_model,
                system_instruction="You are a SQLite expert. Return only a safe SELECT query.",
                temperature=0.0,
            )
            safe_sql = self._validate_read_only(plan.sql)

            async with aiosqlite.connect(self._db_path) as db:
                db.row_factory = aiosqlite.Row
                try:
                    cursor = await db.execute(safe_sql)
                    rows = await cursor.fetchall()
                except aiosqlite.OperationalError as sql_err:
                    # Single fast self-correction attempt on schema/column mismatch
                    fix_prompt = (
                        f"{prompt}\n\nPrevious SQL failed with: {sql_err}\n"
                        f"Failed SQL: {safe_sql}\nReturn a corrected SQLite SELECT query."
                    )
                    plan = await self._llm.generate_json(
                        prompt=fix_prompt,
                        schema=_SQLQueryPlan,
                        model=settings.fast_model,
                        system_instruction="You are a SQLite expert. Fix the SELECT query.",
                        temperature=0.0,
                    )
                    safe_sql = self._validate_read_only(plan.sql)
                    cursor = await db.execute(safe_sql)
                    rows = await cursor.fetchall()

            records = [dict(r) for r in rows]
            if not records:
                content = f"SQL Executed: {safe_sql}\nResult: Query returned 0 matching rows."
            else:
                content = f"SQL Executed: {safe_sql}\nRows ({len(records)}): {records}"
            return AgentResult(
                agent_name="SQLDatabaseAgent",
                success=True,
                content=content,
                sources=[f"SQLite:{self._db_path}"],
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except GeminiQuotaError:
            raise
        except Exception as exc:
            return AgentResult(
                agent_name="SQLDatabaseAgent",
                success=False,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
