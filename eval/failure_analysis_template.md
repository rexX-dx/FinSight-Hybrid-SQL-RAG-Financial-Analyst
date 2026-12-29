# FinSight Failure Analysis Template

Use this engineering log after running `python -m eval.evaluate` to inspect every failed or low-scoring item in `eval/results/eval_report.json` (`faithfulness < 0.8`, `answer_relevancy < 0.8`, `context_recall < 1.0`, `sql_accuracy < 1.0`, or missed refusals).

---

## 1. Benchmark Run Metadata
- **Date:** `YYYY-MM-DD`
- **Dataset Version:** `eval/golden_dataset.json` (36 questions)
- **Models:** Router/SQL=`gemini-3.5-flash-lite`, Synthesizer=`gemini-4-hydrogen`, Embeddings=`gemini-embedding-2`
- **Retrieval Config:** `PREFETCH_TOP_K=20`, `RERANK_TOP_N=5`, `HYBRID_ALPHA=0.5`, `RERANK_SCORE_THRESHOLD=0.25`

---

## 2. Failure Mode Taxonomy
| Failure Code | Layer | Symptom | Typical Fix |
| :--- | :--- | :--- | :--- |
| `F1-ROUTE` | Query Router | Misclassified `SQL` vs `RAG` vs `HYBRID`, or missed `in_scope=false` | Add clarifying examples to `_ROUTER_SYSTEM_PROMPT` |
| `F2-SQL` | Text-to-SQL | Wrong column, missing company/year filter, or false `answerable=false` | Refine `_SQL_SYSTEM_PROMPT` rules or schema descriptions |
| `F3-RETRIEVAL` | Weaviate Hybrid | Expected page missed in top-20 prefetch (filter too strict or alpha skewed) | Tune `HYBRID_ALPHA` or broaden metadata filter fallback |
| `F4-RERANK` | Cohere Reranker | Relevant chunk ranked outside top-5 or dropped below `RERANK_SCORE_THRESHOLD` | Adjust `PREFETCH_TOP_K`, `RERANK_TOP_N`, or threshold |
| `F5-SYNTH` | Synthesizer | Missing `[Doc.pdf, p. X]` inline citation or unsupported claim | Tighten `_SYNTH_SYSTEM_PROMPT` grounding instructions |
| `F6-GUARDRAIL` | Refusal Policy | Hallucinated answer on out-of-scope query, or false refusal on valid query | Tune `RERANK_SCORE_THRESHOLD` and router scope rules |

---

## 3. Logged Failure Cases (Populate from `eval_report.json`)

| Question ID | Mode | Failure Code | Observed Issue | Root Cause | Fix Applied | Re-Eval Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *e.g., hyb-02* | *baseline* | *F3-RETRIEVAL* | *Missed `Apple_2024_10K.pdf p.5` in top-5* | *Dense-only search ranked FY2025 summary higher* | *Enabled BM25 (`alpha=0.5`) + Cohere top-20->top-5 rerank* | *Recall 0% -> 100%* |
| | | | | | | |
| | | | | | | |

---

## 4. Key Engineering Takeaways
1. **Baseline Dense vs. Hybrid + Reranking:** Document specific cases where BM25 exact keyword matching (e.g., `CoWoS-L`, `DMA`, `GB200 NVL72`, `EU State Aid`) + Cohere cross-encoder reranking recovered exact filing pages missed by dense-only top-5 retrieval.
2. **Latency & Free-Tier Reliability:** Note any `503` / `429` retry spikes observed during evaluation and whether `RETRY_BASE_DELAY_SECONDS` or `--delay` mitigated them.
