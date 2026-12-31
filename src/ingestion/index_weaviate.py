"""Index parsed PDF chunks into Weaviate Cloud (v4) with Gemini dense embeddings.

Weaviate natively indexes `text` with BM25 alongside our self-provided
`gemini-embedding-2` dense vectors, enabling hybrid search with metadata
filtering (`company`, `fiscal_year`, `page_number`).

Run locally after `parse_pdfs.py` (never executed on the Render runtime server).
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections.abc import Iterator
from typing import TypeVar

import weaviate
from google import genai
from google.genai import types
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.data import DataObject
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter

from src.config import Settings, get_settings
from src.ingestion.parse_pdfs import DocumentChunk, load_chunks
from src.retry import call_with_retry, is_daily_quota_exhausted, is_transient_api_error

logger = logging.getLogger(__name__)
_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_COLLECTION_VERIFIED: set[str] = set()
T = TypeVar("T")


def _batched(items: list[T], batch_size: int) -> Iterator[list[T]]:
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]


def connect_weaviate_cloud(settings: Settings) -> weaviate.WeaviateClient:
    """Create an authenticated Weaviate Cloud v4 client."""
    return weaviate.connect_to_weaviate_cloud(
        cluster_url=settings.weaviate_url,
        auth_credentials=Auth.api_key(settings.weaviate_api_key),
    )


def ensure_collection(
    client: weaviate.WeaviateClient,
    collection_name: str,
    *,
    recreate: bool = False,
) -> weaviate.collections.Collection:
    """Create the Weaviate collection for self-provided vectors + native BM25."""
    if not recreate and collection_name in _COLLECTION_VERIFIED:
        return client.collections.get(collection_name)

    exists = client.collections.exists(collection_name)
    if exists and recreate:
        print(f"Deleting existing Weaviate collection '{collection_name}'...")
        client.collections.delete(collection_name)
        _COLLECTION_VERIFIED.discard(collection_name)
        exists = False

    if not exists:
        print(
            f"Creating Weaviate collection '{collection_name}' "
            "(self-provided dense vectors + native BM25 text index)..."
        )
        properties = [
            Property(
                name="text",
                data_type=DataType.TEXT,
                tokenization=Tokenization.WORD,
            ),
            Property(
                name="company",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="ticker",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="document_name",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="dataset_id",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
            ),
            Property(name="fiscal_year", data_type=DataType.INT),
            Property(name="page_number", data_type=DataType.INT),
            Property(name="chunk_index", data_type=DataType.INT),
        ]

        if hasattr(Configure, "Vectors") and hasattr(Configure.Vectors, "self_provided"):
            created = client.collections.create(
                name=collection_name,
                vector_config=Configure.Vectors.self_provided(),
                properties=properties,
            )
            _COLLECTION_VERIFIED.add(collection_name)
            return created

        created = client.collections.create(
            name=collection_name,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=properties,
        )
        _COLLECTION_VERIFIED.add(collection_name)
        return created

    collection = client.collections.get(collection_name)
    existing_props = {p.name for p in collection.config.get().properties}
    if "dataset_id" not in existing_props:
        collection.config.add_property(
            Property(
                name="dataset_id",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
            )
        )
    _COLLECTION_VERIFIED.add(collection_name)
    return collection


def _parse_retry_delay_seconds(exc: BaseException, fallback: float) -> float:
    """Extract server-suggested retry delay from Gemini 429 error text when present."""
    match = _RETRY_IN_RE.search(str(exc))
    if match:
        return min(max(float(match.group(1)) + 1.0, 1.0), 65.0)
    return min(fallback, 30.0)


def embed_batch(
    genai_client: genai.Client,
    texts: list[str],
    settings: Settings,
    *,
    max_rpm_waits: int = 3,
) -> list[list[float]]:
    """Generate dense document embeddings, honoring Gemini 429 retry-after hints."""
    # Wrap each text as a separate Content so `gemini-embedding-2` does not
    # collapse a list[str] into a single multi-part Content via `t_contents`.
    contents = [
        types.Content(parts=[types.Part.from_text(text=t)]) for t in texts
    ]

    for attempt in range(max_rpm_waits + 1):
        try:
            response = genai_client.models.embed_content(
                model=settings.gemini_embedding_model,
                contents=contents,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=settings.embedding_dimensions,
                ),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embed_content returned empty embeddings.")
            vectors = [list(emb.values) for emb in response.embeddings]
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings, received {len(vectors)}."
                )
            return vectors
        except Exception as exc:
            if (
                attempt >= max_rpm_waits
                or is_daily_quota_exhausted(exc)
                or not is_transient_api_error(exc)
            ):
                raise
            wait_s = _parse_retry_delay_seconds(exc, fallback=12.0 * (attempt + 1))
            logger.warning(
                "gemini_embed_batch hit transient/429 error (attempt %d/%d); waiting %.1fs.",
                attempt + 1,
                max_rpm_waits,
                wait_s,
            )
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit in embed_batch.")


def build_data_objects(
    chunks: list[DocumentChunk],
    dense_vectors: list[list[float]],
) -> list[DataObject]:
    """Assemble Weaviate DataObjects pairing text, metadata, UUIDs, and vectors."""
    objects: list[DataObject] = []
    for chunk, dense in zip(chunks, dense_vectors, strict=True):
        objects.append(
            DataObject(
                uuid=chunk.chunk_id,
                properties={
                    "text": chunk.text,
                    "company": chunk.company,
                    "ticker": chunk.ticker,
                    "fiscal_year": chunk.fiscal_year,
                    "page_number": chunk.page_number,
                    "document_name": chunk.document_name,
                    "dataset_id": chunk.dataset_id,
                    "chunk_index": chunk.chunk_index,
                },
                vector=dense,
            )
        )
    return objects


def _upsert_batch(
    collection: weaviate.collections.Collection,
    objects: list[DataObject],
    *,
    check_exists: bool = True,
) -> None:
    """Insert new objects directly (fast path) or replace existing ones by UUID."""
    if not check_exists:
        result = collection.data.insert_many(objects)
        if result.has_errors:
            first_err = next(iter(result.errors.values()))
            raise RuntimeError(f"Weaviate batch insert error: {first_err}")
        return

    to_insert: list[DataObject] = []
    for obj in objects:
        if obj.uuid is not None and collection.data.exists(obj.uuid):
            collection.data.replace(
                uuid=obj.uuid,
                properties=obj.properties,
                vector=obj.vector,
            )
        else:
            to_insert.append(obj)

    if to_insert:
        result = collection.data.insert_many(to_insert)
        if result.has_errors:
            first_err = next(iter(result.errors.values()))
            raise RuntimeError(f"Weaviate batch insert error: {first_err}")


def index_chunk_list(
    chunks: list[DocumentChunk],
    *,
    settings: Settings | None = None,
    genai_client: genai.Client | None = None,
    weaviate_client: weaviate.WeaviateClient | None = None,
    recreate: bool = False,
    check_exists: bool = True,
    batch_size: int = 50,
    batch_delay: float = 0.25,
    verbose: bool = False,
) -> int:
    """Embed and upsert a list of DocumentChunks into the single Weaviate collection."""
    if not chunks:
        return 0
    cfg = settings or get_settings()
    g_client = genai_client or genai.Client(api_key=cfg.gemini_api_key)

    def _run(w_client: weaviate.WeaviateClient) -> int:
        if not w_client.is_ready():
            raise RuntimeError("Weaviate Cloud cluster is not ready.")
        collection = ensure_collection(
            w_client,
            cfg.weaviate_collection_name,
            recreate=recreate,
        )
        total_upserted = 0
        batches = list(_batched(chunks, batch_size))
        for idx, batch in enumerate(batches, start=1):
            dense_vectors = embed_batch(g_client, [c.text for c in batch], cfg)
            objects = build_data_objects(batch, dense_vectors)
            call_with_retry(
                lambda objs=objects: _upsert_batch(
                    collection, objs, check_exists=check_exists
                ),
                operation="weaviate_upsert",
            )
            total_upserted += len(objects)
            if verbose:
                print(
                    f"Batch {idx}/{len(batches)}: indexed {total_upserted}/{len(chunks)} chunks"
                )
            if idx < len(batches) and batch_delay > 0:
                time.sleep(batch_delay)
        return total_upserted

    if weaviate_client is not None:
        return _run(weaviate_client)
    with connect_weaviate_cloud(cfg) as own_w_client:
        return _run(own_w_client)


def delete_dataset_vectors(
    dataset_id: str,
    *,
    settings: Settings | None = None,
    weaviate_client: weaviate.WeaviateClient | None = None,
) -> int:
    """Delete all Weaviate objects tagged with `dataset_id`."""
    if dataset_id == "default":
        raise ValueError("Refusing to delete default dataset vectors.")
    cfg = settings or get_settings()

    def _run(w_client: weaviate.WeaviateClient) -> int:
        if not w_client.collections.exists(cfg.weaviate_collection_name):
            return 0
        collection = w_client.collections.get(cfg.weaviate_collection_name)
        res = call_with_retry(
            lambda: collection.data.delete_many(
                where=Filter.by_property("dataset_id").equal(dataset_id)
            ),
            operation="weaviate_delete_dataset",
        )
        return int(getattr(res, "successful", 0) or 0)

    if weaviate_client is not None:
        return _run(weaviate_client)
    with connect_weaviate_cloud(cfg) as own_w_client:
        return _run(own_w_client)


def index_chunks(
    *,
    recreate: bool = False,
    batch_size: int = 20,
    batch_delay: float = 1.0,
    dry_run: bool = False,
) -> int:
    """Load parsed chunks and upsert them into Weaviate Cloud."""
    settings = get_settings()
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks for indexing.")

    if dry_run:
        sample = chunks[0]
        print(
            f"[DRY RUN] Sample chunk: {sample.document_name} p.{sample.page_number} "
            f"| dataset_id={sample.dataset_id} | company={sample.company} "
            f"| fiscal_year={sample.fiscal_year} | chars={len(sample.text)}"
        )
        return len(chunks)

    settings.validate_required_secrets(require_cohere=False)
    genai_client = genai.Client(api_key=settings.gemini_api_key)

    with connect_weaviate_cloud(settings) as weaviate_client:
        total_upserted = index_chunk_list(
            chunks,
            settings=settings,
            genai_client=genai_client,
            weaviate_client=weaviate_client,
            recreate=recreate,
            batch_size=batch_size,
            batch_delay=batch_delay,
            verbose=True,
        )
        collection = weaviate_client.collections.get(settings.weaviate_collection_name)
        agg = collection.aggregate.over_all(total_count=True)
        print(
            f"Indexing complete. Collection '{settings.weaviate_collection_name}' "
            f"now holds {agg.total_count} objects."
        )

    return total_upserted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index parsed financial PDF chunks into Weaviate Cloud."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Weaviate collection before indexing.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Chunks per embedding/upsert batch (default: 20).",
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=1.0,
        help="Seconds to pause between batches for free-tier RPM limits (default: 1.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate chunk loading without calling Gemini or Weaviate.",
    )
    args = parser.parse_args()

    index_chunks(
        recreate=args.recreate,
        batch_size=args.batch_size,
        batch_delay=args.batch_delay,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
