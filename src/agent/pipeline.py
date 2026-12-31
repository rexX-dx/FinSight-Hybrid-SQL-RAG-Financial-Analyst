"""End-to-end FinSight Hybrid SQL + RAG orchestration pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import sys
import time

from google import genai
from google.genai import types

from src.agent.router import QueryRouter
from src.agent.synthesizer import CitationSynthesizer
from src.config import Settings, get_settings
from src.retrieval.hybrid_search import WeaviateHybridRetriever
from src.retrieval.reranker import CohereReranker
from src.retrieval.sql_engine import inspect_sqlite_schema, run_text_to_sql
from src.schemas import (
    AnalystResponse,
    Citation,
    DatasetMode,
    PipelineMetrics,
    RetrievedChunk,
    SQLResult,
    TokenUsage,
)

logger = logging.getLogger(__name__)


class FinSightPipeline:
    """Coordinates query routing, SQL execution, Weaviate hybrid search, Cohere reranking, and synthesis."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.validate_required_secrets(require_cohere=True)
        # Bound per-request Gemini HTTP latency (milliseconds) so hung calls fail fast.
        self.genai_client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=self.settings.llm_timeout_seconds * 1000
            ),
        )
        self.router = QueryRouter(self.settings, self.genai_client)
        self.retriever = WeaviateHybridRetriever(self.settings, self.genai_client)
        self.reranker = CohereReranker(self.settings)
        self.synthesizer = CitationSynthesizer(self.settings, self.genai_client)

    def close(self) -> None:
        """Release underlying network clients cleanly."""
        self.retriever.close()
        if hasattr(self.genai_client, "close"):
            try:
                self.genai_client.close()
            except Exception:
                pass

    def __enter__(self) -> FinSightPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def answer_question(
        self,
        question: str,
        *,
        dataset_mode: DatasetMode = "default",
        session_id: str | None = None,
        db_ro_uri: str | None = None,
        has_sql: bool = True,
        has_rag: bool = True,
        pdf_names: list[str] | None = None,
        use_reranker: bool = True,
        hybrid_alpha: float | None = None,
        prefetch_top_k: int | None = None,
        rerank_top_n: int | None = None,
    ) -> AnalystResponse:
        """Run the full Hybrid SQL + RAG workflow and return a structured AnalystResponse."""
        overall_start = time.perf_counter()
        total_tokens = TokenUsage()

        active_dataset_id = "default" if dataset_mode == "default" else (session_id or "")
        active_ro_uri = db_ro_uri or self.settings.sqlite_ro_uri
        schema_summary = ""
        if has_sql:
            schema_summary = inspect_sqlite_schema(active_ro_uri)

        # 1. Query Routing (with Smart Route Override in custom mode)
        router_out = self.router.route(
            question,
            dataset_mode=dataset_mode,
            has_sql=has_sql,
            has_rag=has_rag,
            schema_summary=schema_summary,
            pdf_names=pdf_names,
        )
        decision = router_out.decision
        total_tokens = total_tokens + router_out.token_usage

        sql_result: SQLResult | None = None
        final_chunks: list[RetrievedChunk] = []
        retrieval_latency_ms = 0.0
        rerank_latency_ms = 0.0

        if decision.in_scope:
            need_sql = decision.route in ("SQL", "HYBRID") and has_sql
            need_rag = decision.route in ("RAG", "HYBRID") and has_rag

            def _exec_sql() -> SQLResult:
                return run_text_to_sql(
                    question,
                    companies=decision.companies if dataset_mode == "default" else None,
                    fiscal_years=decision.fiscal_years if dataset_mode == "default" else None,
                    db_ro_uri=active_ro_uri,
                    dataset_mode=dataset_mode,
                    schema_description=schema_summary,
                    genai_client=self.genai_client,
                    settings=self.settings,
                )

            def _exec_rag() -> tuple[list[RetrievedChunk], float, float]:
                ret_ms = 0.0
                rr_ms = 0.0
                ret_start = time.perf_counter()
                effective_prefetch = prefetch_top_k or self.settings.prefetch_top_k
                raw_chunks = self.retriever.search(
                    question,
                    dataset_id=active_dataset_id,
                    companies=decision.companies or None,
                    fiscal_years=decision.fiscal_years or None,
                    top_k=effective_prefetch,
                    alpha=hybrid_alpha,
                )
                ret_ms = round((time.perf_counter() - ret_start) * 1000.0, 2)

                # Metadata fallback in default mode if strict year filter returned nothing
                if not raw_chunks and dataset_mode == "default" and decision.fiscal_years:
                    ret_fb_start = time.perf_counter()
                    raw_chunks = self.retriever.search(
                        question,
                        dataset_id=active_dataset_id,
                        companies=decision.companies or None,
                        fiscal_years=None,
                        top_k=effective_prefetch,
                        alpha=hybrid_alpha,
                    )
                    ret_ms = round(
                        ret_ms + (time.perf_counter() - ret_fb_start) * 1000.0, 2
                    )

                if use_reranker and raw_chunks:
                    rr_start = time.perf_counter()
                    reranked = self.reranker.rerank(
                        question,
                        raw_chunks,
                        top_n=rerank_top_n or self.settings.rerank_top_n,
                    )
                    rr_ms = round((time.perf_counter() - rr_start) * 1000.0, 2)
                else:
                    reranked = raw_chunks[: (rerank_top_n or self.settings.rerank_top_n)]
                return reranked, ret_ms, rr_ms

            # 2 & 3. Run SQL and RAG in parallel for HYBRID queries
            if need_sql and need_rag:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    sql_future = pool.submit(_exec_sql)
                    rag_future = pool.submit(_exec_rag)
                    sql_result = sql_future.result()
                    final_chunks, retrieval_latency_ms, rerank_latency_ms = rag_future.result()
                total_tokens = total_tokens + sql_result.token_usage
            elif need_sql:
                sql_result = _exec_sql()
                total_tokens = total_tokens + sql_result.token_usage
            elif need_rag:
                final_chunks, retrieval_latency_ms, rerank_latency_ms = _exec_rag()

        # 4. Grounded Synthesis & Guardrail Enforcement
        synth = self.synthesizer.synthesize(
            question=question,
            route=decision.route,
            in_scope=decision.in_scope,
            sql_result=sql_result,
            chunks=final_chunks,
            enforce_rerank_threshold=use_reranker,
            dataset_mode=dataset_mode,
        )
        total_tokens = total_tokens + synth.token_usage

        total_latency_ms = round((time.perf_counter() - overall_start) * 1000.0, 2)

        threshold = self.settings.rerank_score_threshold
        if use_reranker and any(c.rerank_score is not None for c in final_chunks):
            cited_chunks = [
                c for c in final_chunks if (c.rerank_score or 0.0) >= threshold
            ]
        else:
            cited_chunks = final_chunks

        citations = [
            Citation(
                document_name=c.document_name,
                page_number=c.page_number,
                company=c.company,
                fiscal_year=c.fiscal_year,
                rerank_score=c.rerank_score,
                snippet=c.text[:260].strip() + ("..." if len(c.text) > 260 else ""),
            )
            for c in cited_chunks
        ]

        metrics = PipelineMetrics(
            total_latency_ms=total_latency_ms,
            router_latency_ms=router_out.latency_ms,
            sql_latency_ms=sql_result.latency_ms if sql_result else 0.0,
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            synthesis_latency_ms=synth.latency_ms,
            token_usage=total_tokens,
        )

        logger.info(
            "query_completed route=%s refused=%s total_ms=%.1f retrieval_ms=%.1f "
            "rerank_ms=%.1f synth_ms=%.1f tokens=%d",
            decision.route,
            synth.refused,
            metrics.total_latency_ms,
            metrics.retrieval_latency_ms,
            metrics.rerank_latency_ms,
            metrics.synthesis_latency_ms,
            metrics.token_usage.total_tokens,
        )

        return AnalystResponse(
            question=question,
            answer=synth.answer,
            route=decision.route,
            refused=synth.refused,
            refusal_reason=synth.refusal_reason,
            sql_query=sql_result.sql_query if sql_result else None,
            sql_columns=sql_result.columns if sql_result else [],
            sql_rows=sql_result.rows if sql_result else [],
            citations=citations,
            retrieved_contexts=[c.text for c in cited_chunks],
            metrics=metrics,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    sample_q = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Compare NVIDIA and Apple operating margins in FY2025 and explain what drove NVIDIA's expansion."
    )
    with FinSightPipeline() as pipeline:
        res = pipeline.answer_question(sample_q)
    print(f"\nRoute: {res.route} | Refused: {res.refused}")
    if res.sql_query:
        print(f"SQL: {res.sql_query}")
    print(f"\nAnswer:\n{res.answer}")
    if res.citations:
        print("\nCitations:")
        for cit in res.citations:
            print(f" - {cit.document_name} - Page {cit.page_number} (rerank={cit.rerank_score})")
    print(f"\nMetrics: {res.metrics.model_dump()}")
