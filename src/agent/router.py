"""Structured Query Router classifying questions into SQL, RAG, or HYBRID."""

from __future__ import annotations

import time
from typing import Any

from google import genai
from google.genai import types

from src.config import Settings, get_settings
from src.retry import call_with_retry
from src.schemas import DatasetMode, RouterDecision, RouterOutput, TokenUsage

_ROUTER_SYSTEM_PROMPT = """
You are the query router for FinSight, an enterprise financial analyst covering ONLY:
- Companies: Apple (AAPL), Microsoft (MSFT), NVIDIA (NVDA)
- Fiscal Years: 2023, 2024, 2025 (10-K qualitative filings focus on FY2024-FY2025; SQLite metrics cover FY2023-FY2025)

Available Data Sources:
1. SQL (`data/financials.db`): Exact annual numbers for revenue, gross profit, gross margin %, operating income, operating margin %, net income, net margin %, R&D spend, R&D % of revenue, and YoY revenue growth %.
2. RAG (Weaviate 10-K filings): Qualitative disclosures — business strategy, AI initiatives, risk factors (supply chain, TSMC, export controls, antitrust, competition, cybersecurity), segment narratives, and management commentary.

Routing Rules:
- `SQL`: Purely quantitative, numeric lookup, ranking, arithmetic, or metric comparison questions (e.g., "Compare NVIDIA and Apple operating margins in FY2025", "Which company had the highest R&D spend in FY2024?").
- `RAG`: Purely qualitative questions about strategy, risks, regulatory challenges, products, or management commentary (e.g., "What export control risks did NVIDIA disclose?", "How is Apple approaching AI privacy?").
- `HYBRID`: Questions requiring BOTH exact financial figures/comparisons AND qualitative explanations or drivers (e.g., "How much did Microsoft's revenue grow in FY2025 and what drove it?", "Compare NVIDIA's operating margin expansion with the risks disclosed in its 10-K.").

Scope & Filter Extraction Rules:
- Set `in_scope=false` if the question asks about unsupported companies (e.g., Tesla, Google, Amazon, Meta), real-time stock prices/market cap/PE ratios, personal investment advice, or unrelated general knowledge (e.g., weather, recipes).
- Populate `companies` using ONLY canonical names from ["Apple", "Microsoft", "NVIDIA"] mentioned or implied. Leave empty `[]` if asking across all covered companies or if out-of-scope.
- Populate `fiscal_years` with explicit years (e.g., [2025] or [2024, 2025]). Leave empty `[]` if unspecified or asking about multi-year trends.
""".strip()


def _extract_usage(response: Any) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
        completion_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        total_tokens=int(getattr(meta, "total_token_count", 0) or 0),
    )


def _build_custom_router_prompt(schema_summary: str, pdf_names: list[str]) -> str:
    pdf_list = ", ".join(pdf_names) if pdf_names else "Uploaded PDF documents"
    return f"""
You are the query router for FinSight running on a user-uploaded custom dataset.

Available Data Sources in this Session:
1. SQL (Session SQLite tables):
{schema_summary}

2. RAG (Uploaded PDFs indexed in Weaviate): {pdf_list}

Routing Rules:
- `SQL`: Questions asking for aggregations, filtering, counts, rankings, arithmetic, or values present in the SQL tables above.
- `RAG`: Questions asking for qualitative explanations, policies, summaries, or narrative text likely found in the uploaded PDFs.
- `HYBRID`: Questions requiring BOTH exact figures from the SQL tables AND qualitative context from the uploaded PDFs.

Rules:
- Set `in_scope=true` for any question related to the uploaded tables or PDFs. Only set `in_scope=false` for completely unrelated general knowledge (e.g., cooking recipes, live weather, personal medical/investment advice).
- Leave `companies` and `fiscal_years` empty `[]` in custom mode.
""".strip()


class QueryRouter:
    """Classifies user questions into SQL, RAG, or HYBRID with metadata filters."""

    def __init__(
        self,
        settings: Settings | None = None,
        genai_client: genai.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.genai_client = genai_client or genai.Client(
            api_key=self.settings.gemini_api_key
        )

    def route(
        self,
        question: str,
        *,
        dataset_mode: DatasetMode = "default",
        has_sql: bool = True,
        has_rag: bool = True,
        schema_summary: str = "",
        pdf_names: list[str] | None = None,
    ) -> RouterOutput:
        """Return structured RouterDecision, latency, and token usage."""
        # Smart Route Override for single-modality custom sessions
        if dataset_mode == "custom":
            if has_sql and not has_rag:
                return RouterOutput(
                    decision=RouterDecision(
                        route="SQL",
                        companies=[],
                        fiscal_years=[],
                        in_scope=True,
                        reasoning="Custom session contains structured tables only; forced SQL route.",
                    ),
                    latency_ms=0.0,
                    token_usage=TokenUsage(),
                )
            if has_rag and not has_sql:
                return RouterOutput(
                    decision=RouterDecision(
                        route="RAG",
                        companies=[],
                        fiscal_years=[],
                        in_scope=True,
                        reasoning="Custom session contains PDFs only; forced RAG route.",
                    ),
                    latency_ms=0.0,
                    token_usage=TokenUsage(),
                )

        start = time.perf_counter()
        system_prompt = (
            _ROUTER_SYSTEM_PROMPT
            if dataset_mode == "default"
            else _build_custom_router_prompt(schema_summary, pdf_names or [])
        )

        def _call() -> Any:
            return self.genai_client.models.generate_content(
                model=self.settings.gemini_router_model,
                contents=f"User question: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=RouterDecision,
                ),
            )

        response = call_with_retry(_call, operation="gemini_query_router")
        decision = RouterDecision.model_validate_json(response.text)
        elapsed = (time.perf_counter() - start) * 1000.0
        return RouterOutput(
            decision=decision,
            latency_ms=round(elapsed, 2),
            token_usage=_extract_usage(response),
        )
