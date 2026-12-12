from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Incoming user query payload."""

    query: str = Field(min_length=2, max_length=2000)

    @field_validator("query")
    @classmethod
    def strip_and_validate(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return cleaned


class RouteDecision(BaseModel):
    """Output of the fast intent router."""

    use_docs: bool = Field(description="Whether internal enterprise documents are needed.")
    use_sql: bool = Field(description="Whether structured SQL database querying is needed.")
    use_web: bool = Field(description="Whether live external web research is needed.")
    needs_reasoning: bool = Field(
        description="True for multi-source synthesis, comparisons, or analysis; False for simple lookups."
    )
    needs_fact_check: bool = Field(
        description="True when claims must be strictly verified against retrieved evidence."
    )
    rationale: str = Field(default="", description="Brief one-line routing reason.")


class AgentResult(BaseModel):
    """Standardized output from any data-gathering or processing agent."""

    agent_name: str
    success: bool
    content: str = ""
    sources: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


class FactCheckResult(BaseModel):
    """Structured output from the Fact-Checking Agent."""

    is_grounded: bool = Field(description="True if all key claims are supported by evidence.")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Confidence from 0.0 to 1.0.")
    flagged_claims: list[str] = Field(
        default_factory=list,
        description="Any claims not supported by the retrieved context.",
    )
    verified_summary: str = Field(
        description="Verified or corrected summary ready for response generation."
    )


class QueryResponse(BaseModel):
    """Non-streaming API response with full latency breakdown."""

    query: str
    answer: str
    cache_hit: bool = False
    route: RouteDecision | None = None
    agents_used: list[str] = Field(default_factory=list)
    fact_check: FactCheckResult | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
