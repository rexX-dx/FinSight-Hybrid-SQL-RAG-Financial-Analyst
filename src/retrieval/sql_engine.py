"""Safe read-only Text-to-SQL engine backed by SQLite (`mode=ro`) and Gemini."""

from __future__ import annotations

from contextlib import closing
import json
import re
import sqlite3
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.retry import call_with_retry
from src.schemas import DatasetMode, SQLResult, TokenUsage


def inspect_sqlite_schema(ro_uri: str, *, sample_rows: int = 3) -> str:
    """Dynamically inspect tables, columns, types, and sample rows from a read-only SQLite DB."""
    parts: list[str] = []
    with closing(sqlite3.connect(ro_uri, uri=True, timeout=5.0)) as conn:
        conn.row_factory = sqlite3.Row
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        if not tables:
            return "No user tables found in SQLite database."

        for table in tables:
            safe_table = table.replace('"', '""')
            cols = conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
            col_lines = [
                f"- {col['name']} {col['type'] or 'TEXT'}"
                + (" PRIMARY KEY" if col["pk"] else "")
                for col in cols
            ]
            row_count = conn.execute(
                f'SELECT COUNT(*) AS cnt FROM "{safe_table}"'
            ).fetchone()["cnt"]
            samples = [
                dict(r)
                for r in conn.execute(
                    f'SELECT * FROM "{safe_table}" LIMIT ?', (sample_rows,)
                ).fetchall()
            ]
            parts.append(
                f"Table `{table}` ({row_count} rows):\n"
                + "\n".join(col_lines)
                + (
                    f"\nSample rows: {json.dumps(samples, default=str)}"
                    if samples
                    else ""
                )
            )
    return "\n\n".join(parts)


def build_sql_system_prompt(schema_description: str, dataset_mode: DatasetMode) -> str:
    """Build Text-to-SQL system prompt from the dynamically inspected SQLite schema."""
    unit_note = (
        "All dollar columns in `financial_metrics` are in USD millions; percentage columns are 0-100 (e.g., 62.42 means 62.42%)."
        if dataset_mode == "default"
        else "Respect the exact column names, types, and value formats shown in the sample rows."
    )
    return f"""
You are a senior financial data engineer writing safe, accurate SQLite SELECT queries.
Use ONLY the dynamically inspected schema below:

{schema_description}

Rules:
1. Output a single valid SQLite SELECT statement (no comments, no semicolons, no DML/DDL).
2. Prefer explicit column aliases and clear ORDER BY clauses. Quote identifiers with double quotes if needed.
3. {unit_note}
4. If the question is a HYBRID question combining numbers AND qualitative drivers (e.g., "How much did X grow and what drove it?"), ALWAYS set `answerable=true` and generate a SELECT query for the quantitative portion available in the schema above (another RAG step handles the qualitative explanation).
5. Only set `answerable=false` and `sql_query=""` if NO quantitative metric in the question maps to the tables/columns above.
6. Never invent tables or columns outside the schema above.
""".strip()

_FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|PRAGMA|ATTACH|DETACH|CREATE|REPLACE|VACUUM|REINDEX|TRUNCATE)\b",
    re.IGNORECASE,
)
_COMMENTS_RE = re.compile(r"(--|/\*|\*/)")
_STARTS_WITH_SELECT_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)


class _SQLGenerationPayload(BaseModel):
    answerable: bool
    sql_query: str = ""
    reasoning: str = ""


class SQLValidationError(ValueError):
    """Raised when generated SQL fails read-only security validation."""


def validate_sql(sql: str) -> str:
    """Enforce strict SELECT-only SQLite safety validation."""
    cleaned = _CODE_FENCE_RE.sub("", sql.strip()).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise SQLValidationError("Generated SQL query is empty.")
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are prohibited.")
    if _COMMENTS_RE.search(cleaned):
        raise SQLValidationError("SQL comments are prohibited.")
    if not _STARTS_WITH_SELECT_RE.match(cleaned):
        raise SQLValidationError("Only SELECT queries are permitted.")
    forbidden_match = _FORBIDDEN_KEYWORDS_RE.search(cleaned)
    if forbidden_match:
        raise SQLValidationError(
            f"Forbidden SQL keyword detected: {forbidden_match.group(1).upper()}"
        )
    if "sqlite_master" in cleaned.lower() or "sqlite_schema" in cleaned.lower():
        raise SQLValidationError("Access to SQLite system tables is prohibited.")

    return cleaned


def execute_readonly_sql(
    sql: str,
    ro_uri: str,
    *,
    max_rows: int = 100,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate and execute a SELECT query against `financials.db?mode=ro`."""
    safe_sql = validate_sql(sql)
    with closing(sqlite3.connect(ro_uri, uri=True, timeout=5.0)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(safe_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(max_rows)
        rows = [dict(row) for row in fetched]
    return columns, rows


def _extract_token_usage(response: Any) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
        completion_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        total_tokens=int(getattr(meta, "total_token_count", 0) or 0),
    )


def run_text_to_sql(
    question: str,
    *,
    companies: list[str] | None = None,
    fiscal_years: list[int] | None = None,
    db_ro_uri: str | None = None,
    dataset_mode: DatasetMode = "default",
    schema_description: str | None = None,
    genai_client: genai.Client | None = None,
    settings: Settings | None = None,
) -> SQLResult:
    """Generate a safe SELECT query via Gemini and execute it in read-only mode."""
    cfg = settings or get_settings()
    active_ro_uri = db_ro_uri or cfg.sqlite_ro_uri
    client = genai_client or genai.Client(api_key=cfg.gemini_api_key)
    start = time.perf_counter()

    try:
        resolved_schema = schema_description or inspect_sqlite_schema(active_ro_uri)
        system_prompt = build_sql_system_prompt(resolved_schema, dataset_mode)
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000.0
        return SQLResult(
            answerable=False,
            error=f"Failed to inspect SQLite schema: {exc}",
            latency_ms=round(elapsed, 2),
        )

    hint_parts: list[str] = []
    if companies and dataset_mode == "default":
        hint_parts.append(f"Detected companies: {', '.join(companies)}")
    if fiscal_years:
        hint_parts.append(f"Detected fiscal years: {', '.join(str(y) for y in fiscal_years)}")
    hint_block = "\n".join(hint_parts)
    user_prompt = f"Question: {question}" + (f"\n{hint_block}" if hint_block else "")

    def _generate() -> Any:
        return client.models.generate_content(
            model=cfg.gemini_sql_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=_SQLGenerationPayload,
            ),
        )

    try:
        response = call_with_retry(_generate, operation="gemini_text_to_sql")
        usage = _extract_token_usage(response)
        payload = _SQLGenerationPayload.model_validate_json(response.text)

        if not payload.answerable or not payload.sql_query.strip():
            elapsed = (time.perf_counter() - start) * 1000.0
            return SQLResult(
                answerable=False,
                error=payload.reasoning or "Question cannot be answered from SQL schema.",
                latency_ms=round(elapsed, 2),
                token_usage=usage,
            )

        safe_sql = validate_sql(payload.sql_query)
        columns, rows = execute_readonly_sql(safe_sql, active_ro_uri)
        elapsed = (time.perf_counter() - start) * 1000.0
        return SQLResult(
            sql_query=safe_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            answerable=True,
            latency_ms=round(elapsed, 2),
            token_usage=usage,
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000.0
        return SQLResult(
            answerable=False,
            error=str(exc),
            latency_ms=round(elapsed, 2),
        )
