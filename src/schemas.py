"""Shared Pydantic schemas for retrieval, routing, synthesis, API, and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteType = Literal["SQL", "RAG", "HYBRID"]
DatasetMode = Literal["default", "custom"]
CompanyName = Literal["Apple", "Microsoft", "NVIDIA"]


class TableSchemaSummary(BaseModel):
    """Detected SQLite table schema for an uploaded CSV/Excel sheet."""

    table_name: str
    columns: list[str]
    row_count: int


class UploadResponse(BaseModel):
    """Response returned by `POST /upload` after session ingestion."""

    session_id: str
    has_sql: bool
    has_rag: bool
    tables_summary: list[TableSchemaSummary] = Field(default_factory=list)
    indexed_chunks: int = 0


class SessionDeleteResponse(BaseModel):
    """Response returned by `DELETE /session/{session_id}`."""

    session_id: str
    deleted_sqlite: bool
    deleted_vectors: int


class TokenUsage(BaseModel):
    """LLM token usage counters."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class RetrievedChunk(BaseModel):
    """A retrieved document chunk from Weaviate with optional Cohere rerank score."""

    chunk_id: str
    text: str
    company: str
    ticker: str
    fiscal_year: int
    page_number: int
    document_name: str
    chunk_index: int
    hybrid_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    """User-facing source citation for a retrieved document page."""

    document_name: str
    page_number: int
    company: str
    fiscal_year: int
    rerank_score: float | None = None
    snippet: str = ""


class SQLResult(BaseModel):
    """Output of the read-only Text-to-SQL engine."""

    sql_query: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    answerable: bool = True
    error: str | None = None
    latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class RouterDecision(BaseModel):
    """Structured routing output produced by the query router LLM."""

    route: RouteType
    companies: list[CompanyName] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    in_scope: bool = True
    reasoning: str = ""


class RouterOutput(BaseModel):
    """Router decision paired with latency and token accounting."""

    decision: RouterDecision
    latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class PipelineMetrics(BaseModel):
    """End-to-end latency and token usage telemetry."""

    total_latency_ms: float = 0.0
    router_latency_ms: float = 0.0
    sql_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    synthesis_latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class AnalystResponse(BaseModel):
    """Complete structured answer returned by the FinSight pipeline and API."""

    question: str
    answer: str
    route: RouteType
    refused: bool = False
    refusal_reason: str | None = None
    sql_query: str | None = None
    sql_columns: list[str] = Field(default_factory=list)
    sql_rows: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    metrics: PipelineMetrics = Field(default_factory=PipelineMetrics)
