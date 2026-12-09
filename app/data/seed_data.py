"""Seeds a local SQLite enterprise database and internal knowledge documents."""

from pathlib import Path
import aiosqlite

from app.config import settings
from app.data.generate_pdf import ensure_enterprise_pdf

ENTERPRISE_DOCS: list[dict[str, str]] = [
    {
        "id": "policy-remote-work",
        "title": "Enterprise Hybrid & Remote Work Policy (2026)",
        "content": (
            "Employees in Engineering, Data Science, and Product may work remotely up to 3 days "
            "per week. Core collaboration hours are 10:00 AM to 3:00 PM local time. Annual home "
            "office stipend is $1,200 per full-time employee, reimbursed via Expensify."
        ),
    },
    {
        "id": "security-data-governance",
        "title": "Enterprise Data Governance & AI Security Standard",
        "content": (
            "All SQL analytics agents must execute strictly READ-ONLY queries with a maximum "
            "row limit of 100 rows. PII fields such as SSN and personal phone numbers are "
            "masked at the warehouse layer. External web research results must be fact-checked "
            "before inclusion in executive reports."
        ),
    },
    {
        "id": "q3-strategy-memo",
        "title": "Q3 2026 Enterprise AI & Cloud Strategy Memo",
        "content": (
            "Our top strategic priority for FY2026 is reducing customer support resolution "
            "latency by 40% using multi-agent RAG systems. Cloud infrastructure budget is "
            "capped at $450,000 for Q3, with North America and EMEA targeted for 25% YoY "
            "enterprise ARR growth."
        ),
    },
    {
        "id": "sla-incident-response",
        "title": "Production SLA & Incident Response Playbook",
        "content": (
            "Tier-1 enterprise APIs carry a 99.95% uptime SLA and a p95 latency target under "
            "2.5 seconds. Severity-1 incidents require acknowledgement within 15 minutes and "
            "executive notification within 30 minutes."
        ),
    },
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    budget_usd REAL NOT NULL,
    headcount INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_revenue (
    id INTEGER PRIMARY KEY,
    region TEXT NOT NULL,
    quarter TEXT NOT NULL,
    revenue_usd REAL NOT NULL,
    deals_closed INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    status TEXT NOT NULL,
    spend_usd REAL NOT NULL
);
"""


async def init_database(db_path: str = settings.db_path) -> None:
    """Create and seed the enterprise SQLite database and PDF handbook if missing."""
    ensure_enterprise_pdf(f"{settings.docs_dir}/enterprise_intelligence_handbook_2026.pdf")
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    async with aiosqlite.connect(path) as db:
        await db.executescript(SCHEMA_SQL)

        cursor = await db.execute("SELECT COUNT(*) FROM departments")
        count = (await cursor.fetchone())[0]
        if count == 0:
            await db.executemany(
                "INSERT INTO departments (id, name, budget_usd, headcount) VALUES (?, ?, ?, ?)",
                [
                    (1, "Data Science & AI", 1250000.0, 28),
                    (2, "Cloud Engineering", 1800000.0, 42),
                    (3, "Enterprise Sales", 950000.0, 35),
                    (4, "Security & Compliance", 620000.0, 14),
                ],
            )
            await db.executemany(
                "INSERT INTO sales_revenue (id, region, quarter, revenue_usd, deals_closed) VALUES (?, ?, ?, ?, ?)",
                [
                    (1, "North America", "Q1-2026", 4200000.0, 48),
                    (2, "North America", "Q2-2026", 4850000.0, 55),
                    (3, "EMEA", "Q1-2026", 2100000.0, 27),
                    (4, "EMEA", "Q2-2026", 2650000.0, 34),
                    (5, "APAC", "Q1-2026", 1450000.0, 19),
                    (6, "APAC", "Q2-2026", 1720000.0, 22),
                ],
            )
            await db.executemany(
                "INSERT INTO projects (id, name, department, status, spend_usd) VALUES (?, ?, ?, ?, ?)",
                [
                    (1, "Multi-Agent RAG Platform", "Data Science & AI", "In Progress", 310000.0),
                    (2, "Zero-Trust IAM Rollout", "Security & Compliance", "Completed", 185000.0),
                    (3, "Global Kubernetes Mesh", "Cloud Engineering", "In Progress", 420000.0),
                    (4, "EMEA Partner Portal", "Enterprise Sales", "At Risk", 140000.0),
                ],
            )
            await db.commit()
