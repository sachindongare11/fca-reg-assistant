"""Provider-neutral LLM interface. Provider SDKs are imported only inside fca_rag.llm."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

from fca_rag.llm.pricing import cost_usd


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    stop_reason: str = ""

    @property
    def cost_usd(self) -> float | None:
        return cost_usd(self.provider, self.model, self.input_tokens, self.output_tokens)

    def to_dict(self) -> dict:
        return {**asdict(self), "cost_usd": self.cost_usd}


class LLMRefusal(RuntimeError):
    """The provider declined to answer (safety refusal), as opposed to an API error."""


class LLM(ABC):
    provider: str
    model: str

    @abstractmethod
    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 4000) -> LLMResponse:
        """One system + user turn. json_mode asks the provider for a JSON object."""
