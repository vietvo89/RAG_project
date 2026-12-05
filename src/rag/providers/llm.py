"""Chat model factory: closed (Anthropic) or local (any OpenAI-compatible server)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from rag.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    # Constructor kwargs are passed as a mapping: langchain-* field aliases differ across versions
    # (e.g. `model` vs `model_name`), and this keeps the call site stable and type-checkable.
    common: dict[str, Any] = {
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "timeout": settings.llm_timeout_s,
        "max_retries": 2,
    }
    if settings.llm_provider == "closed":
        from langchain_anthropic import ChatAnthropic

        anthropic_kwargs: dict[str, Any] = {
            **common,
            "model": settings.llm_model,
            "api_key": settings.anthropic_api_key,
        }
        return ChatAnthropic(**anthropic_kwargs)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        **common,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or SecretStr("not-needed"),
    )
