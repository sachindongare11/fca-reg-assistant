"""OpenAI adapter (Responses API)."""

import time

from openai import OpenAI

from fca_rag.llm.base import LLM, LLMResponse


class OpenAIProvider(LLM):
    provider = "openai"

    def __init__(self, model: str, api_key: str | None = None, reasoning_effort: str | None = None):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(api_key=api_key)

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 4000) -> LLMResponse:
        kwargs: dict = {"model": self.model, "instructions": system, "input": user, "max_output_tokens": max_tokens}
        if json_mode:
            # OpenAI requires the word "json" in the input (not just the instructions).
            kwargs["text"] = {"format": {"type": "json_object"}}
            kwargs["input"] = f"{user}\n\nRespond with a JSON object."
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        t0 = time.perf_counter()
        resp = self.client.responses.create(**kwargs)
        latency = (time.perf_counter() - t0) * 1000
        usage = resp.usage
        return LLMResponse(
            text=resp.output_text or "",
            provider=self.provider,
            model=resp.model or self.model,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            latency_ms=round(latency, 1),
            stop_reason=resp.status or "",
        )
