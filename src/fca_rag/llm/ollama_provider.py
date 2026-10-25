"""Ollama adapter (local models over Ollama's HTTP API)."""

import time

import httpx

from fca_rag.llm.base import LLM, LLMResponse


class OllamaProvider(LLM):
    provider = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=300)

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 4000) -> LLMResponse:
        body: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        t0 = time.perf_counter()
        r = self.http.post(f"{self.base_url}/api/chat", json=body)
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            provider=self.provider,
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            stop_reason=data.get("done_reason", ""),
        )
