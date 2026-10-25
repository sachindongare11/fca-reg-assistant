"""LLM access. The only package that talks to provider SDKs.

Configured by environment variables:
  LLM_PROVIDER     openai | anthropic | ollama          (default openai)
  LLM_MODEL        model for answers                     (provider default if empty)
  JUDGE_PROVIDER   provider for the citation judge       (defaults to LLM_PROVIDER)
  JUDGE_MODEL      model for the citation judge          (defaults to LLM_MODEL)
  OPENAI_API_KEY / ANTHROPIC_API_KEY / OLLAMA_BASE_URL
"""

from typing import Literal

from fca_rag import settings
from fca_rag.llm.base import LLM, LLMRefusal, LLMResponse

DEFAULT_MODELS = {
    "openai": "gpt-6.1-sol",
    "anthropic": "claude-opus-5-5",
    "ollama": "llama3.1:8b",
}

__all__ = ["LLM", "LLMRefusal", "LLMResponse", "get_llm"]


def get_llm(role: Literal["answer", "judge"] = "answer") -> LLM:
    provider = (settings.get("LLM_PROVIDER") or "openai").lower()
    model = settings.get("LLM_MODEL") or ""
    if role == "judge":
        provider = (settings.get("JUDGE_PROVIDER") or provider).lower()
        model = settings.get("JUDGE_MODEL") or model
    model = model or DEFAULT_MODELS.get(provider, "")
    if not model:
        raise RuntimeError(f"no model configured for provider {provider!r}; set LLM_MODEL")

    if provider == "openai":
        from fca_rag.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(model, api_key=settings.get("OPENAI_API_KEY") or None)
    if provider == "anthropic":
        from fca_rag.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model, api_key=settings.get("ANTHROPIC_API_KEY") or None)
    if provider == "ollama":
        from fca_rag.llm.ollama_provider import OllamaProvider

        return OllamaProvider(model, base_url=settings.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise RuntimeError(f"unknown LLM_PROVIDER {provider!r}")
