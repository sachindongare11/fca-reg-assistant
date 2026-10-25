"""USD per 1M tokens (input, output). Used for cost-per-question metrics.

Prices change: check the provider's pricing page and update this table. A model missing
from the table reports cost as None rather than a guess. Local (ollama) models cost 0.
"""

import re

PRICES: dict[tuple[str, str], tuple[float, float]] = {
    # Anthropic first-party API rates.
    ("anthropic", "claude-opus-5-5"): (4.00, 20.00),
    ("anthropic", "claude-sonnet-5-5"): (2.00, 10.00),
    ("anthropic", "claude-haiku-5-5"): (0.10, 0.50),
    # OpenAI standard tier, <=272K input. Source: developers.openai.com/api/docs/pricing,
    # read 2026-10-25.
    ("openai", "gpt-6-astra"): (10.00, 50.00),
    ("openai", "gpt-6.1-sol"): (2.00, 10.00),
    ("openai", "gpt-6-sol"): (2.00, 10.00),
    ("openai", "gpt-6-luna"): (0.10, 0.50),
    ("openai", "gpt-5.6-sol"): (4.00, 20.00),
    ("openai", "gpt-5.6-terra"): (2.00, 12.00),
    ("openai", "gpt-5.6-luna"): (0.20, 1.20),
    ("openai", "gpt-5.5"): (5.00, 30.00),
    ("openai", "gpt-5.4"): (2.50, 15.00),
    ("openai", "gpt-5.4-mini"): (0.75, 4.50),
    ("openai", "gpt-5.4-nano"): (0.20, 1.25),
    ("openai", "gpt-5-mini"): (0.25, 2.00),
    ("openai", "gpt-4.1"): (2.00, 8.00),
    ("openai", "gpt-4.1-mini"): (0.40, 1.60),
}


def cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    if provider == "ollama":
        return 0.0
    price = PRICES.get((provider, model))
    if price is None:  # dated snapshot, e.g. "gpt-5.4-mini-2026-03-17" -> "gpt-5.4-mini"
        base = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
        price = PRICES.get((provider, base))
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
