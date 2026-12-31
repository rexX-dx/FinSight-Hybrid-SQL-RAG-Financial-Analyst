"""FastAPI backend for FinSight: Hybrid SQL + RAG Financial Analyst."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
from pathlib import Path
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent.pipeline import FinSightPipeline
from src.config import PROJECT_ROOT, Settings, get_settings
from src.ingestion.index_weaviate import delete_dataset_vectors, index_chunk_list
from src.ingestion.parse_pdfs import DocumentChunk, parse_pdf_bytes
from src.ingestion.session_store import (
    delete_session_files,
    ingest_structured_files,
    load_session,
    save_session_manifest,
    validate_session_id,
)
from src.schemas import (
    AnalystResponse,
    DatasetMode,
    SessionDeleteResponse,
    TableSchemaSummary,
    UploadResponse,
)


class _StructuredFormatter(logging.Formatter):
    """Emit structured JSON log lines for Render log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging(level: str) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(_StructuredFormatter())
    root.handlers = [handler]


logger = logging.getLogger("finsight.api")
_pipeline_lock = threading.Lock()
_cache_lock = threading.Lock()
_query_cache: OrderedDict[tuple[str, str, str], tuple[float, AnalystResponse]] = OrderedDict()


def _normalize_cache_key(
    dataset_mode: DatasetMode, session_id: str | None, question: str
) -> tuple[str, str, str]:
    normalized_q = " ".join(question.lower().split())
    return (dataset_mode, session_id or "default", normalized_q)


def _cache_get(key: tuple[str, str, str], ttl_seconds: int) -> AnalystResponse | None:
    if ttl_seconds <= 0:
        return None
    now = time.monotonic()
    with _cache_lock:
        entry = _query_cache.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if now >= expires_at:
            _query_cache.pop(key, None)
            return None
        _query_cache.move_to_end(key)
        return response


def _cache_set(
    key: tuple[str, str, str],
    response: AnalystResponse,
    ttl_seconds: int,
    max_entries: int,
) -> None:
    if ttl_seconds <= 0 or max_entries <= 0:
        return
    expires_at = time.monotonic() + ttl_seconds
    with _cache_lock:
        _query_cache[key] = (expires_at, response)
        _query_cache.move_to_end(key)
        while len(_query_cache) > max_entries:
            _query_cache.popitem(last=False)


def _cache_purge_session(session_id: str) -> None:
    with _cache_lock:
        stale_keys = [k for k in _query_cache if k[1] == session_id]
        for k in stale_keys:
            _query_cache.pop(k, None)


class QueryRequest(BaseModel):
    """Incoming financial question payload."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural language question about the active dataset.",
    )
    dataset_mode: DatasetMode = Field(
        default="default",
        description="Use 'default' (Apple/Microsoft/NVIDIA) or 'custom' (uploaded session).",
    )
    session_id: str | None = Field(
        default=None,
        description="Session UUID returned by POST /upload when dataset_mode='custom'.",
    )


class HealthResponse(BaseModel):
    """Service readiness payload."""

    status: str
    app_name: str
    environment: str
    sqlite_ready: bool
    models: dict[str, str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _configure_logging(settings.log_level)
    app.state.settings = settings
    app.state.pipeline = None
    logger.info(
        "api_startup",
        extra={
            "structured": {
                "event": "api_startup",
                "environment": settings.app_env,
                "sqlite_exists": settings.sqlite_db_path.exists(),
            }
        },
    )
    try:
        yield
    finally:
        pipeline: FinSightPipeline | None = getattr(app.state, "pipeline", None)
        if pipeline is not None:
            pipeline.close()
            logger.info("api_shutdown", extra={"structured": {"event": "api_shutdown"}})


def _get_or_init_pipeline(app: FastAPI) -> FinSightPipeline:
    """Thread-safe lazy singleton so `/health` passes immediately on Render cold starts."""
    pipeline: FinSightPipeline | None = getattr(app.state, "pipeline", None)
    if pipeline is not None:
        return pipeline

    with _pipeline_lock:
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            settings: Settings = app.state.settings
            pipeline = FinSightPipeline(settings=settings)
            app.state.pipeline = pipeline
    return pipeline


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Hybrid SQL + Weaviate RAG Financial Intelligence API",
        lifespan=lifespan,
    )

    origins = list(settings.cors_origin_list)
    if settings.app_env == "development":
        for dev_origin in (
            "http://localhost:8501",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5500",
            "http://127.0.0.1:5500",
            "null",
        ):
            if dev_origin not in origins:
                origins.append(dev_origin)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    async def serve_frontend():
        index_path = PROJECT_ROOT / "index.html"
        if index_path.exists():
            return FileResponse(index_path, media_type="text/html")
        return {"service": settings.app_name, "docs": "/docs", "health": "/health"}

    @app.get("/architecture", include_in_schema=False)
    @app.get("/architecture.html", include_in_schema=False)
    async def serve_architecture():
        arch_path = PROJECT_ROOT / "architecture.html"
        if arch_path.exists():
            return FileResponse(arch_path, media_type="text/html")
        raise HTTPException(status_code=404, detail="Architecture page not found.")

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            app_name=cfg.app_name,
            environment=cfg.app_env,
            sqlite_ready=cfg.sqlite_db_path.exists(),
            models={
                "router": cfg.gemini_router_model,
                "sql": cfg.gemini_sql_model,
                "synthesizer": cfg.gemini_synth_model,
                "embedding": cfg.gemini_embedding_model,
                "reranker": cfg.cohere_rerank_model,
            },
        )

    @app.post("/upload", response_model=UploadResponse, tags=["Session"])
    async def upload_dataset(
        request: Request,
        structured_files: list[UploadFile] | None = File(default=None),
        pdf_files: list[UploadFile] | None = File(default=None),
    ) -> UploadResponse:
        cfg: Settings = request.app.state.settings
        s_files = [f for f in (structured_files or []) if f.filename]
        p_files = [f for f in (pdf_files or []) if f.filename]
        total_files = len(s_files) + len(p_files)

        if total_files == 0:
            raise HTTPException(
                status_code=400,
                detail="Please upload at least one CSV, Excel, or PDF file.",
            )
        if total_files > cfg.max_upload_files:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {cfg.max_upload_files} files allowed per upload.",
            )

        max_struct_bytes = cfg.max_structured_file_mb * 1024 * 1024
        max_pdf_bytes = cfg.max_pdf_file_mb * 1024 * 1024
        structured_payloads: list[tuple[str, bytes]] = []
        pdf_payloads: list[tuple[str, bytes]] = []

        for f in s_files:
            ext = Path(f.filename or "").suffix.lower()
            if ext not in (".csv", ".xlsx", ".xls"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported structured file '{f.filename}'. Use .csv or .xlsx.",
                )
            data = await f.read()
            if len(data) > max_struct_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{f.filename}' exceeds {cfg.max_structured_file_mb} MB limit.",
                )
            structured_payloads.append((Path(f.filename or "data.csv").name, data))

        for f in p_files:
            ext = Path(f.filename or "").suffix.lower()
            if ext != ".pdf":
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported document '{f.filename}'. Use .pdf.",
                )
            data = await f.read()
            if len(data) > max_pdf_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"PDF '{f.filename}' exceeds {cfg.max_pdf_file_mb} MB limit.",
                )
            pdf_payloads.append((Path(f.filename or "document.pdf").name, data))

        session_id = str(uuid.uuid4())
        tables_summary: list[TableSchemaSummary] = []
        indexed_chunks = 0
        pdf_names = [name for name, _ in pdf_payloads]

        try:
            if structured_payloads:
                tables_summary = await run_in_threadpool(
                    ingest_structured_files,
                    structured_payloads,
                    session_id=session_id,
                    settings=cfg,
                )

            if pdf_payloads:
                all_chunks: list[DocumentChunk] = []
                remaining_pages = cfg.max_pdf_pages_per_session
                for fname, raw_bytes in pdf_payloads:
                    doc_chunks, page_count = await run_in_threadpool(
                        parse_pdf_bytes,
                        raw_bytes,
                        fname,
                        session_id,
                        chunk_size=2400,
                        chunk_overlap=220,
                        max_pages=remaining_pages,
                    )
                    remaining_pages -= page_count
                    all_chunks.extend(doc_chunks)

                if all_chunks:
                    pipeline = await run_in_threadpool(_get_or_init_pipeline, request.app)
                    indexed_chunks = await run_in_threadpool(
                        index_chunk_list,
                        all_chunks,
                        settings=cfg,
                        genai_client=pipeline.genai_client,
                        weaviate_client=pipeline.retriever._get_client(),
                        check_exists=False,
                        batch_size=50,
                        batch_delay=0.2,
                    )

            has_sql = len(tables_summary) > 0
            has_rag = indexed_chunks > 0
            if not has_sql and not has_rag:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded files contained no readable tables or PDF text.",
                )

            await run_in_threadpool(
                save_session_manifest,
                session_id=session_id,
                has_sql=has_sql,
                has_rag=has_rag,
                tables_summary=tables_summary,
                pdf_names=pdf_names,
                settings=cfg,
            )
        except HTTPException:
            await run_in_threadpool(delete_session_files, session_id, cfg)
            raise
        except ValueError as exc:
            await run_in_threadpool(delete_session_files, session_id, cfg)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            await run_in_threadpool(delete_session_files, session_id, cfg)
            err_msg = str(exc)
            logger.exception("upload_failed", extra={"structured": {"session_id": session_id, "error": err_msg}})
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg.upper() or "quota" in err_msg.lower():
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Gemini free-tier embedding limit reached (100 chunks/min). "
                        "Wait ~30–60s and retry, or upload a shorter PDF (earnings release / shareholder letter, 10–30 pages)."
                    ),
                ) from exc
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process uploaded files: {err_msg}",
            ) from exc

        logger.info(
            "upload_completed",
            extra={
                "structured": {
                    "session_id": session_id,
                    "has_sql": has_sql,
                    "has_rag": has_rag,
                    "tables_count": len(tables_summary),
                    "indexed_chunks": indexed_chunks,
                }
            },
        )
        return UploadResponse(
            session_id=session_id,
            has_sql=has_sql,
            has_rag=has_rag,
            tables_summary=tables_summary,
            indexed_chunks=indexed_chunks,
        )

    @app.delete("/session/{session_id}", response_model=SessionDeleteResponse, tags=["Session"])
    async def delete_session(session_id: str, request: Request) -> SessionDeleteResponse:
        cfg: Settings = request.app.state.settings
        try:
            clean_id = validate_session_id(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        deleted_sqlite = await run_in_threadpool(delete_session_files, clean_id, cfg)
        _cache_purge_session(clean_id)
        deleted_vectors = 0
        try:
            pipeline = await run_in_threadpool(_get_or_init_pipeline, request.app)
            deleted_vectors = await run_in_threadpool(
                delete_dataset_vectors,
                clean_id,
                settings=cfg,
                weaviate_client=pipeline.retriever._get_client(),
            )
        except Exception as exc:
            logger.warning(
                "session_vector_cleanup_failed",
                extra={"structured": {"session_id": clean_id, "error": str(exc)}},
            )

        logger.info(
            "session_deleted",
            extra={
                "structured": {
                    "session_id": clean_id,
                    "deleted_sqlite": deleted_sqlite,
                    "deleted_vectors": deleted_vectors,
                }
            },
        )
        return SessionDeleteResponse(
            session_id=clean_id,
            deleted_sqlite=deleted_sqlite,
            deleted_vectors=deleted_vectors,
        )

    @app.post("/query", response_model=AnalystResponse, tags=["Analyst"])
    async def query_analyst(payload: QueryRequest, request: Request) -> AnalystResponse:
        request_id = str(uuid.uuid4())[:8]
        cfg: Settings = request.app.state.settings

        db_ro_uri: str | None = None
        has_sql = True
        has_rag = True
        pdf_names: list[str] | None = None
        clean_session_id: str | None = None

        if payload.dataset_mode == "custom":
            if not payload.session_id:
                raise HTTPException(
                    status_code=400,
                    detail="session_id is required when dataset_mode='custom'.",
                )
            try:
                clean_session_id = validate_session_id(payload.session_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            session_info = await run_in_threadpool(load_session, clean_session_id, cfg)
            if session_info is None:
                raise HTTPException(
                    status_code=410,
                    detail=(
                        "Your uploaded session expired (likely due to free-tier server sleep/restart). "
                        "Please re-upload your files."
                    ),
                )
            has_sql = session_info.has_sql
            has_rag = session_info.has_rag
            db_ro_uri = session_info.db_ro_uri if has_sql else None
            pdf_names = session_info.pdf_names

        clean_question = payload.question.strip()
        cache_key = _normalize_cache_key(
            payload.dataset_mode, clean_session_id, clean_question
        )
        cached = _cache_get(cache_key, cfg.query_cache_ttl_seconds)
        if cached is not None:
            logger.info(
                "query_cache_hit",
                extra={
                    "structured": {
                        "request_id": request_id,
                        "dataset_mode": payload.dataset_mode,
                        "route": cached.route,
                    }
                },
            )
            return cached

        try:
            pipeline = await run_in_threadpool(_get_or_init_pipeline, request.app)
            result = await run_in_threadpool(
                pipeline.answer_question,
                clean_question,
                dataset_mode=payload.dataset_mode,
                session_id=clean_session_id,
                db_ro_uri=db_ro_uri,
                has_sql=has_sql,
                has_rag=has_rag,
                pdf_names=pdf_names,
            )
        except ValueError as exc:
            logger.warning(
                "query_config_error",
                extra={"structured": {"request_id": request_id, "error": str(exc)}},
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception(
                "query_failed",
                extra={"structured": {"request_id": request_id, "error": str(exc)}},
            )
            raise HTTPException(
                status_code=503,
                detail="Upstream AI or vector service temporarily unavailable. Please retry.",
            ) from exc

        logger.info(
            "query_served",
            extra={
                "structured": {
                    "request_id": request_id,
                    "dataset_mode": payload.dataset_mode,
                    "route": result.route,
                    "refused": result.refused,
                    "total_latency_ms": result.metrics.total_latency_ms,
                    "router_latency_ms": result.metrics.router_latency_ms,
                    "sql_latency_ms": result.metrics.sql_latency_ms,
                    "retrieval_latency_ms": result.metrics.retrieval_latency_ms,
                    "rerank_latency_ms": result.metrics.rerank_latency_ms,
                    "synthesis_latency_ms": result.metrics.synthesis_latency_ms,
                    "prompt_tokens": result.metrics.token_usage.prompt_tokens,
                    "completion_tokens": result.metrics.token_usage.completion_tokens,
                    "total_tokens": result.metrics.token_usage.total_tokens,
                    "estimated_cost_usd": 0.0,
                    "citations_count": len(result.citations),
                }
            },
        )
        _cache_set(
            cache_key,
            result,
            cfg.query_cache_ttl_seconds,
            cfg.query_cache_max_entries,
        )
        return result

    return app


app = create_app()
