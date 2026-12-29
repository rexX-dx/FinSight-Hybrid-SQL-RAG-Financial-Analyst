"""Session-scoped upload ingestion & lifecycle management for Custom Upload mode.

Stores structured CSV/Excel tables in `/tmp/finsight_sessions/{session_id}.db`
(via `settings.session_dir`) and a lightweight manifest `{session_id}.json`,
while keeping `pandas` / `openpyxl` imports lazy so Default Mode pays zero RAM.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings
from src.schemas import TableSchemaSummary

_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    has_sql: bool
    has_rag: bool
    db_path: Path
    manifest_path: Path
    tables_summary: list[TableSchemaSummary]
    pdf_names: list[str]

    @property
    def db_ro_uri(self) -> str:
        return f"{self.db_path.resolve().as_uri()}?mode=ro"


def validate_session_id(session_id: str) -> str:
    """Validate UUID4-style session identifier to prevent path traversal."""
    try:
        parsed = uuid.UUID(session_id)
    except ValueError as exc:
        raise ValueError("Invalid session_id format.") from exc
    return str(parsed)


def sanitize_identifier(raw: str, *, prefix: str = "col") -> str:
    """Sanitize table/column name to lowercase alphanumeric + underscores."""
    cleaned = _SANITIZE_RE.sub("_", raw.strip().lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = prefix
    if cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned


def _deduplicate_names(names: list[str], *, prefix: str = "col") -> list[str]:
    seen: dict[str, int] = {}
    unique: list[str] = []
    for raw in names:
        base = sanitize_identifier(str(raw), prefix=prefix)
        count = seen.get(base, 0)
        seen[base] = count + 1
        unique.append(base if count == 0 else f"{base}_{count}")
    return unique


def _read_csv_bytes(payload: bytes) -> "pd.DataFrame":  # noqa: F821
    import pandas as pd

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(payload), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode CSV file as UTF-8 or Latin-1.")


def ingest_structured_files(
    files: list[tuple[str, bytes]],
    *,
    session_id: str,
    settings: Settings,
) -> list[TableSchemaSummary]:
    """Parse CSV/Excel payloads with pandas and write sanitized tables to SQLite."""
    if not files:
        return []

    import pandas as pd

    settings.session_dir.mkdir(parents=True, exist_ok=True)
    db_path = settings.session_dir / f"{session_id}.db"
    if db_path.exists():
        db_path.unlink()

    summaries: list[TableSchemaSummary] = []
    used_tables: set[str] = set()

    with closing(sqlite3.connect(db_path)) as conn:
        for filename, payload in files:
            stem = Path(filename).stem
            ext = Path(filename).suffix.lower()

            sheets: list[tuple[str, pd.DataFrame]] = []
            if ext == ".csv":
                df = _read_csv_bytes(payload)
                sheets.append((stem, df))
            elif ext in (".xlsx", ".xls"):
                excel_sheets = pd.read_excel(io.BytesIO(payload), sheet_name=None)
                for sheet_name, df in excel_sheets.items():
                    base = stem if len(excel_sheets) == 1 else f"{stem}_{sheet_name}"
                    sheets.append((base, df))
            else:
                raise ValueError(f"Unsupported structured file extension: '{ext}'")

            for raw_table_name, df in sheets:
                if df.empty and len(df.columns) == 0:
                    continue
                df = df.copy()
                df.columns = _deduplicate_names([str(c) for c in df.columns], prefix="col")

                table_name = sanitize_identifier(raw_table_name, prefix="tbl")
                candidate = table_name
                suffix = 1
                while candidate in used_tables:
                    candidate = f"{table_name}_{suffix}"
                    suffix += 1
                used_tables.add(candidate)

                df.to_sql(candidate, conn, if_exists="replace", index=False)
                summaries.append(
                    TableSchemaSummary(
                        table_name=candidate,
                        columns=list(df.columns),
                        row_count=int(len(df)),
                    )
                )
        conn.commit()

    if not summaries and db_path.exists():
        db_path.unlink()
    return summaries


def save_session_manifest(
    *,
    session_id: str,
    has_sql: bool,
    has_rag: bool,
    tables_summary: list[TableSchemaSummary],
    pdf_names: list[str],
    settings: Settings,
) -> None:
    """Persist lightweight session capabilities metadata alongside the SQLite file."""
    settings.session_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.session_dir / f"{session_id}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "has_sql": has_sql,
                "has_rag": has_rag,
                "tables_summary": [t.model_dump() for t in tables_summary],
                "pdf_names": pdf_names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_session(session_id: str, settings: Settings) -> SessionInfo | None:
    """Load session metadata and verify its `/tmp` files still exist."""
    clean_id = validate_session_id(session_id)
    db_path = settings.session_dir / f"{clean_id}.db"
    manifest_path = settings.session_dir / f"{clean_id}.json"

    if not manifest_path.exists():
        return None

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    has_sql = bool(data.get("has_sql", False))
    has_rag = bool(data.get("has_rag", False))
    if has_sql and not db_path.exists():
        return None

    return SessionInfo(
        session_id=clean_id,
        has_sql=has_sql,
        has_rag=has_rag,
        db_path=db_path,
        manifest_path=manifest_path,
        tables_summary=[
            TableSchemaSummary(**t) for t in data.get("tables_summary", [])
        ],
        pdf_names=list(data.get("pdf_names", [])),
    )


def delete_session_files(session_id: str, settings: Settings) -> bool:
    """Remove session SQLite DB and manifest JSON from `/tmp/finsight_sessions`."""
    clean_id = validate_session_id(session_id)
    db_path = settings.session_dir / f"{clean_id}.db"
    manifest_path = settings.session_dir / f"{clean_id}.json"
    deleted_sqlite = False
    if db_path.exists():
        db_path.unlink()
        deleted_sqlite = True
    if manifest_path.exists():
        manifest_path.unlink()
    return deleted_sqlite
