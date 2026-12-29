"""Weaviate Cloud v4 hybrid retriever (BM25 + Gemini dense embeddings + metadata filters)."""

from __future__ import annotations

from google import genai
from google.genai import types
import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery

from src.config import Settings, get_settings
from src.retry import call_with_retry
from src.schemas import RetrievedChunk

_COMPANY_NORMALIZATION: dict[str, str] = {
    "apple": "Apple",
    "apple inc": "Apple",
    "apple inc.": "Apple",
    "aapl": "Apple",
    "microsoft": "Microsoft",
    "microsoft corporation": "Microsoft",
    "msft": "Microsoft",
    "nvidia": "NVIDIA",
    "nvidia corporation": "NVIDIA",
    "nvda": "NVIDIA",
}


def normalize_company(name: str) -> str:
    """Map company variants/tickers to canonical indexed `company` metadata values."""
    return _COMPANY_NORMALIZATION.get(name.strip().lower(), name.strip())


def build_weaviate_filter(
    *,
    dataset_id: str = "default",
    companies: list[str] | None = None,
    fiscal_years: list[int] | None = None,
    page_number: int | None = None,
) -> Filter:
    """Build strict dataset-isolated Weaviate metadata Filter."""
    clauses = [Filter.by_property("dataset_id").equal(dataset_id)]

    if dataset_id == "default":
        if companies:
            canonical = [normalize_company(c) for c in companies if c.strip()]
            if len(canonical) == 1:
                clauses.append(Filter.by_property("company").equal(canonical[0]))
            elif len(canonical) > 1:
                clauses.append(Filter.by_property("company").contains_any(canonical))

        if fiscal_years:
            years = sorted({int(y) for y in fiscal_years})
            if len(years) == 1:
                clauses.append(Filter.by_property("fiscal_year").equal(years[0]))
            elif len(years) > 1:
                clauses.append(Filter.by_property("fiscal_year").contains_any(years))

    if page_number is not None:
        clauses.append(Filter.by_property("page_number").equal(int(page_number)))

    if len(clauses) == 1:
        return clauses[0]
    return Filter.all_of(clauses)


class WeaviateHybridRetriever:
    """Stateless-friendly Weaviate Cloud v4 hybrid search client."""

    def __init__(
        self,
        settings: Settings | None = None,
        genai_client: genai.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.genai_client = genai_client or genai.Client(
            api_key=self.settings.gemini_api_key
        )
        self._client: weaviate.WeaviateClient | None = None

    def _get_client(self) -> weaviate.WeaviateClient:
        if self._client is None or not self._client.is_connected():
            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self.settings.weaviate_url,
                auth_credentials=Auth.api_key(self.settings.weaviate_api_key),
            )
        return self._client

    def close(self) -> None:
        """Close the underlying Weaviate connection if open."""
        if self._client is not None and self._client.is_connected():
            self._client.close()
        self._client = None

    def __enter__(self) -> WeaviateHybridRetriever:
        self._get_client()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed_query(self, query: str) -> list[float]:
        """Generate a RETRIEVAL_QUERY vector via gemini-embedding-2."""
        wrapped = [types.Content(parts=[types.Part.from_text(text=query)])]

        def _call() -> list[float]:
            response = self.genai_client.models.embed_content(
                model=self.settings.gemini_embedding_model,
                contents=wrapped,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.settings.embedding_dimensions,
                ),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini query embedding returned empty.")
            return list(response.embeddings[0].values)

        return call_with_retry(_call, operation="gemini_embed_query")

    def search(
        self,
        query: str,
        *,
        dataset_id: str = "default",
        companies: list[str] | None = None,
        fiscal_years: list[int] | None = None,
        page_number: int | None = None,
        top_k: int | None = None,
        alpha: float | None = None,
    ) -> list[RetrievedChunk]:
        """Run Weaviate hybrid search (BM25 + dense) isolated by `dataset_id`."""
        effective_k = top_k or self.settings.prefetch_top_k
        effective_alpha = self.settings.hybrid_alpha if alpha is None else alpha
        query_vector = self.embed_query(query)
        weaviate_filter = build_weaviate_filter(
            dataset_id=dataset_id,
            companies=companies,
            fiscal_years=fiscal_years,
            page_number=page_number,
        )

        def _query() -> list[RetrievedChunk]:
            client = self._get_client()
            collection = client.collections.get(self.settings.weaviate_collection_name)
            result = collection.query.hybrid(
                query=query,
                vector=query_vector,
                alpha=effective_alpha,
                filters=weaviate_filter,
                limit=effective_k,
                return_metadata=MetadataQuery(score=True),
            )
            chunks: list[RetrievedChunk] = []
            for obj in result.objects:
                props = obj.properties
                score = float(getattr(obj.metadata, "score", 0.0) or 0.0)
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(obj.uuid),
                        text=str(props.get("text", "")),
                        company=str(props.get("company", "Unknown")),
                        ticker=str(props.get("ticker", "UNKNOWN")),
                        fiscal_year=int(props.get("fiscal_year", 0)),
                        page_number=int(props.get("page_number", 0)),
                        document_name=str(props.get("document_name", "")),
                        chunk_index=int(props.get("chunk_index", 0)),
                        hybrid_score=round(score, 6),
                    )
                )
            return chunks

        return call_with_retry(_query, operation="weaviate_hybrid_search")
