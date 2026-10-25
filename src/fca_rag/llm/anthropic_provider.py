"""Anthropic adapter (Messages API).

Current Claude models reject sampling parameters (temperature etc.) and take reasoning
depth through output_config.effort. Server-side fallbacks re-run a safety-declined
request on a fallback model inside the same call.
"""

import time

import anthropic

from fca_rag.llm.base import LLM, LLMRefusal, LLMResponse

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(LLM):
    provider = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, effort: str = "medium"):
        self.model = model
        self.effort = effort
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 4000) -> LLMResponse:
        if json_mode:
            system += "\n\nRespond with a single JSON object and nothing else."
        t0 = time.perf_counter()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        latency = (time.perf_counter() - t0) * 1000
        if resp.stop_reason == "refusal":
            category = resp.stop_details.category if resp.stop_details else None
            raise LLMRefusal(f"anthropic refused (category={category})")
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=round(latency, 1),
            stop_reason=resp.stop_reason or "",
        )
