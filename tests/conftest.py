import pytest

from rag.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings that never read a real .env and never need network access."""
    return Settings(
        _env_file=None,
        environment="test",
        llm_provider="local",
        llm_base_url="http://localhost:11434/v1",
        embed_provider="local",
        rerank_provider="none",
        api_keys_json='{"test-key": "tenant-a"}',
        max_retrieval_attempts=2,
        max_generation_attempts=2,
        chunk_size=200,
        chunk_overlap=20,
    )
