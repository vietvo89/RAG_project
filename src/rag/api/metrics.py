"""Prometheus metrics. Scrape GET /metrics."""

from prometheus_client import Counter, Histogram

QUERIES_TOTAL = Counter("rag_queries_total", "Queries processed", ["status"])
QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "End-to-end query latency in seconds",
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32, 60),
)
CHUNKS_INGESTED = Counter("rag_ingested_chunks_total", "Chunks written to the vector store")
