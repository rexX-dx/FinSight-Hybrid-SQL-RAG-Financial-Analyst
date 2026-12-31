"""Local PDF parser using PyMuPDF (`pymupdf`) with page-level & table preservation.

Designed to run locally during data ingestion—never on the Render runtime server.
Produces `data/processed/chunks.jsonl` containing page-anchored chunks with
company, ticker, fiscal_year, document_name, and page_number metadata.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import PROJECT_ROOT

if TYPE_CHECKING:
    import pymupdf

RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
PROCESSED_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

_COMPANY_ALIASES: tuple[tuple[str, str, str], ...] = (
    ("apple", "Apple", "AAPL"),
    ("aapl", "Apple", "AAPL"),
    ("microsoft", "Microsoft", "MSFT"),
    ("msft", "Microsoft", "MSFT"),
    ("nvidia", "NVIDIA", "NVDA"),
    ("nvda", "NVIDIA", "NVDA"),
)

_YEAR_RE = re.compile(r"(20\d{2})")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    company: str
    ticker: str
    fiscal_year: int
    page_number: int
    document_name: str
    chunk_index: int
    dataset_id: str = "default"


def infer_document_metadata(pdf_path: Path) -> tuple[str, str, int]:
    """Infer `(company, ticker, fiscal_year)` from filename or fallback text."""
    stem_lower = pdf_path.stem.lower()
    company = "Unknown"
    ticker = "UNKNOWN"
    for keyword, canonical_company, canonical_ticker in _COMPANY_ALIASES:
        if keyword in stem_lower:
            company = canonical_company
            ticker = canonical_ticker
            break

    year_match = _YEAR_RE.search(pdf_path.stem)
    if year_match:
        fiscal_year = int(year_match.group(1))
    else:
        # Fallback: inspect first page text for a 4-digit year
        import pymupdf

        with pymupdf.open(pdf_path) as doc:
            first_text = doc[0].get_text("text") if len(doc) > 0 else ""
        fallback = _YEAR_RE.search(first_text)
        fiscal_year = int(fallback.group(1)) if fallback else 2025

    return company, ticker, fiscal_year


def _format_table_markdown(table_rows: list[list[str | None]]) -> str:
    """Convert PyMuPDF table rows into a clean Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in table_rows:
        cells = [
            re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    if col_count < 2:
        return ""
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def _extract_page_text_with_tables(page: pymupdf.Page) -> str:
    """Extract clean page prose while rendering detected tables as Markdown."""
    import pymupdf

    table_bboxes: list[pymupdf.Rect] = []
    rendered_tables: list[tuple[float, str]] = []

    try:
        finder = page.find_tables()
        raw_tables = sorted(
            finder.tables,
            key=lambda t: pymupdf.Rect(t.bbox).get_area(),
            reverse=True,
        )
        for tbl in raw_tables:
            rect = pymupdf.Rect(tbl.bbox)
            # Skip nested/spurious sub-tables contained inside an already-captured table
            if any(existing.contains(rect) for existing in table_bboxes):
                continue
            md = _format_table_markdown(tbl.extract())
            if md:
                table_bboxes.append(rect)
                rendered_tables.append((rect.y0, f"[Table]\n{md}"))
    except Exception:
        # Gracefully fall back to plain text extraction if table detection fails
        table_bboxes = []
        rendered_tables = []

    if not table_bboxes:
        raw_text = page.get_text("text")
        return re.sub(r"\n{3,}", "\n\n", raw_text).strip()

    # Keep blocks in reading order; replace blocks inside table bounding boxes
    items: list[tuple[float, str]] = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text, _, block_type = block
        if block_type != 0:
            continue
        block_rect = pymupdf.Rect(x0, y0, x1, y1)
        inside_table = any(block_rect.intersects(tb) for tb in table_bboxes)
        if inside_table:
            continue
        cleaned = re.sub(r"[ \t]+", " ", text).strip()
        if cleaned:
            items.append((y0, cleaned))

    items.extend(rendered_tables)
    items.sort(key=lambda pair: pair[0])
    combined = "\n\n".join(text for _, text in items)
    return re.sub(r"\n{3,}", "\n\n", combined).strip()


def chunk_page_text(
    text: str,
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> list[str]:
    """Split single-page text into overlapping chunks without crossing pages."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at paragraph, newline, sentence, or space boundary
            split_pos = max(
                text.rfind("\n\n", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
                text.rfind(". ", start + chunk_size // 2, end),
                text.rfind(" ", start + chunk_size // 2, end),
            )
            if split_pos > start:
                end = split_pos + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _parse_pymupdf_doc(
    doc: pymupdf.Document,
    *,
    document_name: str,
    company: str,
    ticker: str,
    fiscal_year: int,
    dataset_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    """Extract page-anchored DocumentChunks from an open PyMuPDF Document."""
    chunks: list[DocumentChunk] = []
    for page_idx in range(len(doc)):
        page_number = page_idx + 1
        page_text = _extract_page_text_with_tables(doc[page_idx])
        if not page_text:
            continue

        page_chunks = chunk_page_text(
            page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for chunk_idx, content in enumerate(page_chunks):
            key_prefix = "" if dataset_id == "default" else f"{dataset_id}::"
            deterministic_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{key_prefix}{document_name}::p{page_number}::c{chunk_idx}",
                )
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=deterministic_id,
                    text=content,
                    company=company,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    page_number=page_number,
                    document_name=document_name,
                    chunk_index=chunk_idx,
                    dataset_id=dataset_id,
                )
            )
    return chunks


def parse_pdf_file(
    pdf_path: Path,
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
    dataset_id: str = "default",
) -> list[DocumentChunk]:
    """Parse a single PDF file on disk into page-anchored DocumentChunk records."""
    import pymupdf

    company, ticker, fiscal_year = infer_document_metadata(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        return _parse_pymupdf_doc(
            doc,
            document_name=pdf_path.name,
            company=company,
            ticker=ticker,
            fiscal_year=fiscal_year,
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def parse_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    dataset_id: str,
    *,
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
    max_pages: int | None = None,
) -> tuple[list[DocumentChunk], int]:
    """Parse an uploaded PDF byte payload in memory; return `(chunks, page_count)`."""
    import pymupdf

    safe_name = Path(filename).name
    stem = Path(safe_name).stem
    year_match = _YEAR_RE.search(stem)
    fiscal_year = int(year_match.group(1)) if year_match else 0

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        if max_pages is not None and page_count > max_pages:
            raise ValueError(
                f"PDF '{safe_name}' has {page_count} pages (exceeds remaining session budget of {max_pages})."
            )
        chunks = _parse_pymupdf_doc(
            doc,
            document_name=safe_name,
            company=stem,
            ticker="CUSTOM",
            fiscal_year=fiscal_year,
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return chunks, page_count


def parse_all_pdfs(
    pdf_dir: Path = RAW_PDF_DIR,
    output_path: Path = PROCESSED_CHUNKS_PATH,
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> list[DocumentChunk]:
    """Parse all PDFs in `pdf_dir` and write `chunks.jsonl`."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {pdf_dir}. Place 10-K PDFs there or run "
            "`python -m src.ingestion.generate_sample_pdfs` first."
        )

    all_chunks: list[DocumentChunk] = []
    for pdf_path in pdf_files:
        doc_chunks = parse_pdf_file(
            pdf_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        all_chunks.extend(doc_chunks)
        print(f"Parsed {pdf_path.name}: {len(doc_chunks)} chunks")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_chunks)} total chunks to {output_path}")
    return all_chunks


def load_chunks(chunks_path: Path = PROCESSED_CHUNKS_PATH) -> list[DocumentChunk]:
    """Load previously parsed DocumentChunk records from JSONL."""
    if not chunks_path.exists():
        return parse_all_pdfs(output_path=chunks_path)

    records: list[DocumentChunk] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(DocumentChunk(**json.loads(line)))
    return records


if __name__ == "__main__":
    parse_all_pdfs()
