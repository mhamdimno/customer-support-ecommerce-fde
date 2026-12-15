"""Pluggable LLM layer: Amazon Bedrock (default) or any OpenAI-compatible API.

Select the provider with ``LLM_PROVIDER`` in .env:

  * ``bedrock``            Amazon Nova + Titan embeddings (default)
  * ``openai``             OpenAI (needs OPENAI_API_KEY)
  * ``openai_compatible``  Any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio,
                           Groq, Together, ...) via OPENAI_BASE_URL
  * ``none``               Disable model calls; deterministic fallbacks only

Every helper degrades gracefully: when the provider is unconfigured or a call
fails, callers receive ``None`` and fall back to deterministic behaviour, so the
app keeps working with no cloud access at all.
"""
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.services.aws_client import (
    bedrock_control_client,
    clean_credential,
    credentials_configured,
)

_BEDROCK = "bedrock"
_OPENAI = ("openai", "openai_compatible")


def provider() -> str:
    """The active provider name (lower-cased)."""
    return (settings.llm_provider or _BEDROCK).strip().lower()


def ai_enabled() -> bool:
    """True when the selected provider is configured well enough to try."""
    current = provider()
    if current == _BEDROCK:
        return credentials_configured()
    if current == "openai":
        return bool(settings.openai_api_key) and bool(settings.openai_chat_model)
    if current == "openai_compatible":
        # Local servers often need no API key, but do need a base URL + model.
        return bool(settings.openai_base_url) and bool(settings.openai_chat_model)
    return False


@lru_cache(maxsize=1)
def chat_model():
    """Chat model for the active provider (raises only if the provider is invalid)."""
    current = provider()

    if current == _BEDROCK:
        from langchain_aws import ChatBedrock

        return ChatBedrock(
            model_id=settings.bedrock_chat_model,
            region_name=settings.aws_region,
            aws_access_key_id=clean_credential(settings.aws_access_key_id),
            aws_secret_access_key=clean_credential(settings.aws_secret_access_key),
            aws_session_token=clean_credential(settings.aws_session_token),
            bedrock_client=bedrock_control_client(),
            model_kwargs={"temperature": 0},
        )

    if current in _OPENAI:
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": settings.openai_chat_model,
            "temperature": 0,
            "api_key": settings.openai_api_key or "not-needed",
        }
        if current == "openai_compatible":
            kwargs["base_url"] = settings.openai_base_url
        return ChatOpenAI(**kwargs)

    raise RuntimeError(
        f"LLM_PROVIDER={current!r} has no chat model "
        "(use 'bedrock', 'openai', 'openai_compatible' or 'none')"
    )


@lru_cache(maxsize=1)
def embed_model():
    """Embedding model for the active provider (used for RAG/memory)."""
    current = provider()

    if current == _BEDROCK:
        from langchain_aws import BedrockEmbeddings

        return BedrockEmbeddings(
            model_id=settings.bedrock_embed_model,
            region_name=settings.aws_region,
            aws_access_key_id=clean_credential(settings.aws_access_key_id),
            aws_secret_access_key=clean_credential(settings.aws_secret_access_key),
            aws_session_token=clean_credential(settings.aws_session_token),
        )

    if current in _OPENAI:
        from langchain_openai import OpenAIEmbeddings

        kwargs = {
            "model": settings.openai_embed_model or "text-embedding-3-small",
            "api_key": settings.openai_api_key or "not-needed",
        }
        if current == "openai_compatible":
            kwargs["base_url"] = settings.openai_base_url
        return OpenAIEmbeddings(**kwargs)

    raise RuntimeError(f"LLM_PROVIDER={current!r} has no embedding model")


def _as_text(content) -> str:
    print(f"DEBUG: _as_text received content of type {type(content)}")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal content blocks
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def respond(system: str, question: str) -> str:
    """Single-shot completion (raises on failure; see ``generate`` for a safe one)."""
    output = chat_model().invoke(
        [SystemMessage(content=system), HumanMessage(content=question)]
    ).content
    return _as_text(output).strip()


def generate(system: str, user: str, temperature: float = 0.2) -> str | None:
    """Return a model answer, or ``None`` when the provider is unavailable."""
    if not ai_enabled():
        return None
    try:
        model = chat_model().bind(temperature=temperature)
        reply = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return _as_text(reply.content).strip() or None
    except Exception:
        return None


def embed_texts(texts: list[str]) -> list[list[float]] | None:
    if not ai_enabled() or not texts:
        return None
    try:
        return embed_model().embed_documents(texts)
    except Exception:
        return None


def embed_query(text: str) -> list[float] | None:
    if not ai_enabled() or not text:
        return None
    try:
        return embed_model().embed_query(text)
    except Exception:
        return None
