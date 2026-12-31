"""Grounded Citation Synthesizer with strict anti-hallucination refusal guardrails."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from src.config import Settings, get_settings
from src.retry import call_with_retry, is_transient_api_error
from src.schemas import DatasetMode, RetrievedChunk, RouteType, SQLResult, TokenUsage

logger = logging.getLogger(__name__)

_SYNTH_SYSTEM_PROMPT = """
You are FinSight, a meticulous Senior Equity Research & Financial Analyst.
Synthesize a clear, concise, executive-ready answer grounded STRICTLY in the provided evidence.

Strict Grounding & Citation Rules:
1. Every qualitative claim, risk factor, strategic point, or narrative statement MUST include an inline citation in the exact format `[DocumentName.pdf, p. X]` (for example, `[NVIDIA_2025_10K.pdf, p. 3]`).
2. Quantitative figures from SQL results are reported in USD millions unless otherwise noted; state exact figures and units clearly (you may also note billions in parentheses, e.g., `$130,497 million ($130.50 billion)`).
3. NEVER invent, extrapolate, or assume numbers, years, companies, or facts not present in the SQL rows or document excerpts.
4. If the provided evidence only partially answers the question, explicitly state what cannot be answered from the available records.
""".strip()


@dataclass
class SynthesisResult:
    answer: str
    refused: bool
    refusal_reason: str | None
    latency_ms: float
    token_usage: TokenUsage


def _extract_usage(response: Any) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
        completion_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        total_tokens=int(getattr(meta, "total_token_count", 0) or 0),
    )


def _format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No qualitative filing excerpts met the relevance threshold."
    sections: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        score_str = (
            f"rerank={c.rerank_score:.3f}"
            if c.rerank_score is not None
            else f"hybrid={c.hybrid_score:.3f}"
        )
        sections.append(
            f"[Excerpt {idx} | Source: {c.document_name}, p. {c.page_number} | "
            f"Company: {c.company} | FY{c.fiscal_year} | {score_str}]\n{c.text}"
        )
    return "\n\n---\n\n".join(sections)


def _format_sql_for_prompt(sql_result: SQLResult | None) -> str:
    if sql_result is None:
        return "SQL was not executed for this route."
    if not sql_result.answerable or sql_result.error:
        return f"SQL unavailable/error: {sql_result.error or 'Not answerable from schema.'}"
    return (
        f"Executed SQL:\n{sql_result.sql_query}\n\n"
        f"Rows ({sql_result.row_count}):\n"
        f"{json.dumps(sql_result.rows, indent=2)}"
    )


class CitationSynthesizer:
    """Generates strictly cited answers or deterministic refusals when ungrounded."""

    def __init__(
        self,
        settings: Settings | None = None,
        genai_client: genai.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.genai_client = genai_client or genai.Client(
            api_key=self.settings.gemini_api_key
        )

    def synthesize(
        self,
        *,
        question: str,
        route: RouteType,
        in_scope: bool,
        sql_result: SQLResult | None,
        chunks: list[RetrievedChunk],
        enforce_rerank_threshold: bool = True,
        dataset_mode: DatasetMode = "default",
    ) -> SynthesisResult:
        """Synthesize a cited answer or refuse if scope/relevance guardrails fail."""
        if not in_scope:
            if dataset_mode == "custom":
                reason = "Question appears outside the scope of the uploaded dataset."
                msg = (
                    "I cannot answer this question because it does not relate to your "
                    "uploaded tables or PDF documents."
                )
            else:
                reason = "Question is outside FinSight's scope (Apple, Microsoft, NVIDIA FY2023-FY2025 filings and financial metrics)."
                msg = (
                    "I cannot answer this question because it falls outside FinSight's coverage. "
                    "FinSight only analyzes **Apple (AAPL)**, **Microsoft (MSFT)**, and **NVIDIA (NVDA)** "
                    "using their FY2023–FY2025 financial metrics and Form 10-K filings."
                )
            return SynthesisResult(
                answer=msg,
                refused=True,
                refusal_reason=reason,
                latency_ms=0.0,
                token_usage=TokenUsage(),
            )

        sql_ok = (
            sql_result is not None
            and sql_result.answerable
            and sql_result.error is None
            and sql_result.row_count > 0
        )

        threshold = self.settings.rerank_score_threshold
        if enforce_rerank_threshold and any(c.rerank_score is not None for c in chunks):
            relevant_chunks = [
                c for c in chunks if (c.rerank_score or 0.0) >= threshold
            ]
        else:
            relevant_chunks = list(chunks)

        rag_ok = len(relevant_chunks) > 0

        if route == "SQL" and not sql_ok:
            reason = (
                sql_result.error
                if sql_result and sql_result.error
                else "No matching SQL rows found for the requested metric or period."
            )
            hint = (
                "Please check the uploaded table columns and values."
                if dataset_mode == "custom"
                else "Please verify the company (Apple, Microsoft, NVIDIA) and fiscal year (FY2023–FY2025)."
            )
            return SynthesisResult(
                answer=(
                    "I cannot answer this quantitative question from the available database records "
                    f"({reason}). {hint}"
                ),
                refused=True,
                refusal_reason=reason,
                latency_ms=0.0,
                token_usage=TokenUsage(),
            )

        if route == "RAG" and not rag_ok:
            reason = (
                f"No retrieved document excerpts met the rerank relevance threshold ({threshold:.2f})."
            )
            hint = (
                "Try rephrasing your question using terms from your uploaded PDFs."
                if dataset_mode == "custom"
                else "Try narrowing your question to Apple, Microsoft, or NVIDIA's FY2024–FY2025 10-K disclosures."
            )
            return SynthesisResult(
                answer=(
                    "I cannot provide a reliable answer because no excerpts in the indexed documents "
                    f"met the minimum relevance threshold for this question. {hint}"
                ),
                refused=True,
                refusal_reason=reason,
                latency_ms=0.0,
                token_usage=TokenUsage(),
            )

        if route == "HYBRID" and not sql_ok and not rag_ok:
            reason = "Neither SQL metrics nor relevant 10-K filing excerpts were available."
            return SynthesisResult(
                answer=(
                    "I cannot answer this question because neither the financial database nor the "
                    "10-K filings contained sufficiently relevant evidence."
                ),
                refused=True,
                refusal_reason=reason,
                latency_ms=0.0,
                token_usage=TokenUsage(),
            )

        start = time.perf_counter()
        user_prompt = (
            f"User Question: {question}\n"
            f"Route Taken: {route}\n\n"
            f"=== STRUCTURED SQL EVIDENCE ===\n{_format_sql_for_prompt(sql_result)}\n\n"
            f"=== QUALITATIVE 10-K EXCERPTS ===\n{_format_chunks_for_prompt(relevant_chunks)}\n\n"
            "Write a clear, well-structured answer obeying all citation and grounding rules."
        )

        def _call(model_name: str) -> Any:
            return self.genai_client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_SYNTH_SYSTEM_PROMPT,
                    temperature=0.1,
                    max_output_tokens=1024,
                ),
            )

        primary_model = self.settings.gemini_synth_model
        fallback_model = self.settings.gemini_synth_fallback_model
        has_distinct_fallback = bool(fallback_model and fallback_model != primary_model)
        try:
            # Fail fast on primary when a distinct fast fallback model is configured
            response = call_with_retry(
                lambda: _call(primary_model),
                operation="gemini_synthesizer",
                max_retries=0 if has_distinct_fallback else None,
            )
        except Exception as exc:
            if has_distinct_fallback and (
                is_transient_api_error(exc)
                or "resource_exhausted" in str(exc).lower()
                or "429" in str(exc)
                or "503" in str(exc)
                or "timeout" in str(exc).lower()
            ):
                logger.warning(
                    "Primary synthesizer '%s' failed (%s); falling back to '%s'.",
                    primary_model,
                    type(exc).__name__,
                    fallback_model,
                )
                response = call_with_retry(
                    lambda: _call(fallback_model),
                    operation="gemini_synthesizer_fallback",
                )
            else:
                raise
        elapsed = (time.perf_counter() - start) * 1000.0
        return SynthesisResult(
            answer=(response.text or "").strip(),
            refused=False,
            refusal_reason=None,
            latency_ms=round(elapsed, 2),
            token_usage=_extract_usage(response),
        )
