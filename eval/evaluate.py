"""Automated evaluation suite comparing Baseline Dense RAG vs. Hybrid Search + Reranking.

Measures Context Recall, Faithfulness, Answer Relevancy, SQL Execution Accuracy,
Refusal Accuracy, and Average Latency across `eval/golden_dataset.json`, while
respecting free-tier RPM limits via configurable inter-call delays and retries.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.agent.pipeline import FinSightPipeline
from src.config import PROJECT_ROOT, Settings, get_settings
from src.retry import call_with_retry
from src.schemas import AnalystResponse

DEFAULT_DATASET_PATH = PROJECT_ROOT / "eval" / "golden_dataset.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "results"

_JUDGE_SYSTEM_PROMPT = """
You are a strict, impartial financial RAG evaluation judge.
Evaluate the candidate answer against the retrieved context/SQL evidence and reference answer.

Scoring rules (0.0 to 1.0):
- faithfulness: Fraction of factual claims in `candidate_answer` that are directly supported by `evidence` (SQL rows + retrieved document excerpts). Deduct heavily for any invented number, unsupported causal claim, or hallucination. If `candidate_answer` is a proper refusal when evidence is empty/out-of-scope, score 1.0.
- answer_relevancy: How directly, completely, and accurately `candidate_answer` addresses `question` compared to `reference_answer` (0.0 = off-topic/wrong, 1.0 = complete and accurate).
""".strip()


class _JudgeScore(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""


@dataclass
class ItemEvalResult:
    id: str
    category: str
    mode: str
    question: str
    expected_route: str
    actual_route: str
    expected_refusal: bool
    actual_refusal: bool
    context_recall: float | None
    sql_accuracy: float | None
    faithfulness: float
    answer_relevancy: float
    latency_s: float
    sql_query: str | None
    cited_sources: list[str]
    answer_preview: str
    judge_rationale: str


def _value_present_in_rows(expected: Any, rows: list[dict[str, Any]]) -> bool:
    """Check whether expected scalar matches any SQL result cell (with float tolerance)."""
    for row in rows:
        for val in row.values():
            if val is None:
                continue
            if isinstance(expected, (int, float)) and isinstance(val, (int, float)):
                if abs(float(val) - float(expected)) <= 0.15:
                    return True
            elif str(expected).strip().lower() == str(val).strip().lower():
                return True
    return False


def compute_sql_accuracy(
    item: dict[str, Any],
    response: AnalystResponse,
) -> float | None:
    """Return 1.0 if SQL executed cleanly and returned all expected values, else 0.0."""
    expected_vals = item.get("expected_sql_values") or []
    if item["category"] not in ("SQL", "HYBRID") or not expected_vals:
        return None
    if response.refused or not response.sql_rows:
        return 0.0
    matched = sum(
        1 for val in expected_vals if _value_present_in_rows(val, response.sql_rows)
    )
    return 1.0 if matched == len(expected_vals) else matched / len(expected_vals)


def compute_context_recall(
    item: dict[str, Any],
    response: AnalystResponse,
) -> float | None:
    """Compute page-level source recall against `expected_sources`."""
    expected_sources = item.get("expected_sources") or []
    if item["category"] not in ("RAG", "HYBRID") or not expected_sources:
        return None
    retrieved_pairs = {
        (c.document_name, c.page_number) for c in response.citations
    }
    hits = sum(
        1
        for src in expected_sources
        if (src["document_name"], int(src["page_number"])) in retrieved_pairs
    )
    return hits / len(expected_sources)


def judge_answer(
    genai_client: genai.Client,
    settings: Settings,
    item: dict[str, Any],
    response: AnalystResponse,
) -> _JudgeScore:
    """Score faithfulness and answer_relevancy using Gemini structured output."""
    if item["expected_refusal"]:
        if response.refused:
            return _JudgeScore(
                faithfulness=1.0,
                answer_relevancy=1.0,
                rationale="Correctly refused out-of-scope query.",
            )
        return _JudgeScore(
            faithfulness=0.0,
            answer_relevancy=0.0,
            rationale="Failed to refuse out-of-scope query.",
        )

    if response.refused:
        return _JudgeScore(
            faithfulness=1.0,
            answer_relevancy=0.0,
            rationale="False refusal on an in-scope question.",
        )

    evidence_parts: list[str] = []
    if response.sql_rows:
        evidence_parts.append(f"SQL Rows:\n{json.dumps(response.sql_rows, indent=2)}")
    if response.retrieved_contexts:
        evidence_parts.append(
            "Retrieved Excerpts:\n" + "\n---\n".join(response.retrieved_contexts)
        )
    evidence_text = "\n\n".join(evidence_parts) or "No evidence retrieved."

    prompt = (
        f"Question: {item['question']}\n"
        f"Reference Answer: {item['reference_answer']}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        f"Candidate Answer:\n{response.answer}"
    )

    def _call() -> Any:
        return genai_client.models.generate_content(
            model=settings.gemini_router_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_JUDGE_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=_JudgeScore,
            ),
        )

    resp = call_with_retry(_call, operation="gemini_eval_judge")
    return _JudgeScore.model_validate_json(resp.text)


def summarize_mode(results: list[ItemEvalResult]) -> dict[str, Any]:
    """Aggregate benchmark metrics across evaluated items."""
    recalls = [r.context_recall for r in results if r.context_recall is not None]
    sql_accs = [r.sql_accuracy for r in results if r.sql_accuracy is not None]
    faiths = [r.faithfulness for r in results]
    relevs = [r.answer_relevancy for r in results]
    latencies = [r.latency_s for r in results]
    refusal_items = [r for r in results if r.expected_refusal]
    refusal_acc = (
        sum(1 for r in refusal_items if r.actual_refusal) / len(refusal_items)
        if refusal_items
        else 0.0
    )

    return {
        "count": len(results),
        "context_recall": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "faithfulness": round(statistics.mean(faiths), 4) if faiths else 0.0,
        "answer_relevancy": round(statistics.mean(relevs), 4) if relevs else 0.0,
        "sql_execution_accuracy": round(statistics.mean(sql_accs), 4) if sql_accs else 0.0,
        "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "refusal_accuracy": round(refusal_acc, 4),
    }


def format_markdown_table(summaries: dict[str, dict[str, Any]]) -> str:
    """Format README-ready Markdown benchmark comparison table."""
    lines = [
        "| Pipeline Mode | Context Recall | Faithfulness | Answer Relevancy | SQL Execution Accuracy | Avg Latency (s) | Refusal Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "baseline": "Baseline Dense RAG (`alpha=1.0`, no rerank)",
        "hybrid": "Hybrid Search + Cohere Rerank (`alpha=0.5`, top-20 -> top-5)",
    }
    for mode_key, stats in summaries.items():
        lines.append(
            f"| {labels.get(mode_key, mode_key)} "
            f"| {stats['context_recall'] * 100:.1f}% "
            f"| {stats['faithfulness'] * 100:.1f}% "
            f"| {stats['answer_relevancy'] * 100:.1f}% "
            f"| {stats['sql_execution_accuracy'] * 100:.1f}% "
            f"| {stats['avg_latency_s']:.2f}s "
            f"| {stats['refusal_accuracy'] * 100:.1f}% |"
        )
    return "\n".join(lines)


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    delay_seconds: float = 4.0,
    limit: int | None = None,
    mode: str = "both",
    synth_model: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Baseline Dense RAG and/or Hybrid + Rerank evaluation across golden_dataset.json."""
    settings = get_settings()
    if synth_model:
        settings = settings.model_copy(update={"gemini_synth_model": synth_model})
    dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit is not None:
        dataset = dataset[:limit]

    modes = ["baseline", "hybrid"] if mode == "both" else [mode]
    all_results: dict[str, list[ItemEvalResult]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    with FinSightPipeline(settings=settings) as pipeline:
        for mode_name in modes:
            print(f"\n=== Running Evaluation Mode: {mode_name.upper()} ({len(dataset)} questions) ===")
            mode_results: list[ItemEvalResult] = []
            is_hybrid = mode_name == "hybrid"

            for idx, item in enumerate(dataset, start=1):
                response = pipeline.answer_question(
                    item["question"],
                    use_reranker=is_hybrid,
                    hybrid_alpha=settings.hybrid_alpha if is_hybrid else 1.0,
                    prefetch_top_k=settings.prefetch_top_k if is_hybrid else settings.rerank_top_n,
                    rerank_top_n=settings.rerank_top_n,
                )
                judge = judge_answer(pipeline.genai_client, settings, item, response)

                item_res = ItemEvalResult(
                    id=item["id"],
                    category=item["category"],
                    mode=mode_name,
                    question=item["question"],
                    expected_route=item["expected_route"],
                    actual_route="REFUSAL" if response.refused else response.route,
                    expected_refusal=bool(item["expected_refusal"]),
                    actual_refusal=response.refused,
                    context_recall=compute_context_recall(item, response),
                    sql_accuracy=compute_sql_accuracy(item, response),
                    faithfulness=judge.faithfulness,
                    answer_relevancy=judge.answer_relevancy,
                    latency_s=round(response.metrics.total_latency_ms / 1000.0, 2),
                    sql_query=response.sql_query,
                    cited_sources=[
                        f"{c.document_name} p.{c.page_number}" for c in response.citations
                    ],
                    answer_preview=response.answer[:240].replace("\n", " "),
                    judge_rationale=judge.rationale,
                )
                mode_results.append(item_res)
                print(
                    f"[{idx}/{len(dataset)}] {item['id']} ({item['category']}) -> "
                    f"route={item_res.actual_route} recall={item_res.context_recall} "
                    f"sql={item_res.sql_accuracy} faith={item_res.faithfulness:.2f} "
                    f"rel={item_res.answer_relevancy:.2f} ({item_res.latency_s:.2f}s)"
                )

                if idx < len(dataset) and delay_seconds > 0:
                    time.sleep(delay_seconds)

            all_results[mode_name] = mode_results
            summaries[mode_name] = summarize_mode(mode_results)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "eval_report.json"
    report_path.write_text(
        json.dumps(
            {
                "summaries": summaries,
                "results": {
                    k: [asdict(r) for r in v] for k, v in all_results.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md_table = format_markdown_table(summaries)
    summary_path = output_dir / "benchmark_summary.md"
    summary_path.write_text(md_table + "\n", encoding="utf-8")

    print("\n=== Benchmark Summary (Ready for README.md) ===\n")
    print(md_table)
    print(f"\nSaved detailed report to {report_path}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline Dense RAG vs. Hybrid Search + Reranking."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to golden_dataset.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for JSON report and Markdown benchmark summary.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="Seconds to sleep between questions to respect free-tier RPM limits (default: 4.0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions for smoke testing.",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "baseline", "hybrid"],
        default="both",
        help="Which pipeline configuration(s) to evaluate.",
    )
    parser.add_argument(
        "--synth-model",
        type=str,
        default=None,
        help="Override synthesizer model (e.g., gemini-3.5-flash-lite for 72-call free-tier evals).",
    )
    args = parser.parse_args()

    run_evaluation(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        delay_seconds=args.delay,
        limit=args.limit,
        mode=args.mode,
        synth_model=args.synth_model,
    )


if __name__ == "__main__":
    main()
