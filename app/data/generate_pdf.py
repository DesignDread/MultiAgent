"""Generates a comprehensive multi-page Enterprise Intelligence Handbook PDF for RAG."""

from pathlib import Path
from fpdf import FPDF

SECTIONS: list[tuple[str, list[str]]] = [
    (
        "1. FY2026 Executive Strategy & OKRs",
        [
            "Our primary strategic objective for FY2026 is transforming enterprise operations through low-latency Multi-Agent Retrieval-Augmented Generation (RAG) and real-time analytics. By Q4 2026, the company targets a 40% reduction in Tier-1 customer support resolution time and a 25% improvement in internal knowledge discovery efficiency.",
            "Commercial growth targets focus on North America and EMEA, where enterprise Annual Recurring Revenue (ARR) is projected to grow 25% year-over-year. APAC expansion is anchored on partner-led cloud deployments with a target gross margin of 74%.",
            "Executive leadership reviews key operational metrics weekly: p95 AI response latency under 2.5 seconds, SQL analytics accuracy above 98%, and zero unverified external claims in board-level reporting.",
        ],
    ),
    (
        "2. Hybrid Work, Compensation & Travel Policy",
        [
            "Full-time employees in Engineering, Data Science, Product, and Security may work remotely up to 3 days per week. Tuesday and Thursday are designated in-office collaboration days across all regional hubs (San Francisco, London, Bengaluru, and Singapore). Core synchronous hours are 10:00 AM to 3:00 PM local time.",
            "Every full-time employee receives an annual home office stipend of $1,200 USD, reimbursed via Expensify within 10 business days of receipt submission. In addition, the Learning & Development (L&D) allowance is $2,000 USD per fiscal year for certifications, conferences, or cloud lab credits.",
            "Business travel requires manager pre-approval for trips exceeding $1,500 USD. Economy class is standard for flights under 6 hours; premium economy is permitted for international flights exceeding 6 hours. Daily meal per-diem is capped at $85 USD domestically and $110 USD internationally.",
        ],
    ),
    (
        "3. Data Governance, AI Security & Compliance Standard",
        [
            "All automated SQL analytics agents must execute strictly READ-ONLY SELECT queries with an enforced maximum limit of 100 rows per query. Data-mutating statements (INSERT, UPDATE, DELETE, DROP, ALTER) are blocked at both the application validator and database role levels.",
            "Personally Identifiable Information (PII), including Social Security Numbers, personal phone numbers, home addresses, and payment card details, is masked at the data warehouse layer before any LLM or RAG indexing pipeline ingests the data.",
            "External web research results must pass automated groundedness and fact-checking verification before inclusion in executive summaries. Any claim with a fact-check confidence score below 0.80 must be flagged for human review. Audit logs of all AI prompts, retrieved sources, and generated answers are retained for 365 days in accordance with SOC 2 Type II and ISO 27001 controls.",
        ],
    ),
    (
        "4. Cloud Infrastructure, FinOps & Budget Controls",
        [
            "Total cloud infrastructure spend for Q3 2026 is capped at $450,000 USD across compute, vector storage, and managed LLM APIs. Auto-scaling GPU inference clusters must scale down to minimum replica counts outside peak business hours (8:00 PM to 6:00 AM UTC).",
            "To minimize LLM inference costs and latency, engineering teams must implement two-tier semantic caching (L1 exact match and L2 cosine similarity > 0.90) and model tiering: lightweight Flash-tier models for routing, SQL generation, and streaming, reserving heavier reasoning models strictly for multi-source synthesis.",
            "Departmental FinOps alerts trigger at 75%, 90%, and 100% of monthly budget allocation. Any project exceeding its approved spend by more than 10% requires a formal variance review with the VP of Engineering and Finance.",
        ],
    ),
    (
        "5. Production SLA, Incident Response & Disaster Recovery",
        [
            "Tier-1 enterprise APIs and customer-facing AI assistants carry a 99.95% monthly uptime SLA, equivalent to no more than 21.6 minutes of unplanned downtime per month. End-to-end p95 latency must remain under 2.5 seconds for cached or single-agent queries and under 8.0 seconds for multi-agent synthesis.",
            "Severity-1 (Sev-1) incidents - defined as complete service outage, data breach, or PII exposure - require on-call engineer acknowledgement within 15 minutes, war-room mobilization within 20 minutes, and executive notification within 30 minutes. Post-incident blameless postmortems must be published within 48 hours.",
            "Disaster recovery targets a Recovery Time Objective (RTO) of 30 minutes and a Recovery Point Objective (RPO) of 5 minutes. Automated database snapshots run every 5 minutes with cross-region replication.",
        ],
    ),
    (
        "6. Regional Go-To-Market & Partner Operations",
        [
            "North America remains our largest revenue region, prioritizing Fortune 1000 financial services and healthcare accounts. Average enterprise deal size in North America is $88,000 ARR with a typical 75-day sales cycle.",
            "EMEA operations are headquartered in London with GDPR-compliant EU data residency in Frankfurt. Key growth drivers include regulated banking and telecom deployments. Partner-sourced pipeline accounts for 35% of EMEA bookings.",
            "APAC operations focus on Singapore, India, and Japan, leveraging strategic system integrators for enterprise onboarding. Projects marked 'At Risk' in internal trackers require bi-weekly executive sponsor check-ins and a formal 30-day remediation plan.",
        ],
    ),
]


def ensure_enterprise_pdf(output_path: str = "data/docs/enterprise_intelligence_handbook_2026.pdf") -> Path:
    """Generate the multi-page Enterprise Intelligence Handbook PDF if it does not exist."""
    path = Path(output_path)
    if path.exists() and path.stat().st_size > 1000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)

    # Cover / Title Header on Page 1
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Enterprise Intelligence & Operations Handbook (2026)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(
        0,
        8,
        "Confidential Internal Reference - Strategy, Policies, Security, FinOps & SLAs",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(6)

    for heading, paragraphs in SECTIONS:
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            pdf.multi_cell(0, 6.5, para)
            pdf.ln(3)
        pdf.ln(2)

    pdf.output(str(path))
    return path
