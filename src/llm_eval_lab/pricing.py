"""Token price table used for cost estimates.

Prices are USD per 1M tokens and change over time. The defaults below are a snapshot;
override or extend them per run with a ``pricing:`` mapping in your run config::

    pricing:
      claude-opus-5-5: {input: 4.0, output: 20.0}
      my-local-model: {input: 0, output: 0}
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Price(BaseModel):
    """USD per one million tokens."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)


# Snapshot of list prices (USD / 1M tokens). Prices change: verify before budgeting.
DEFAULT_PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00),
    "claude-haiku-5-5": Price(input=0.10, output=0.50),
}


class PriceTable:
    """Looks up prices by model id, with per-run overrides layered on the defaults."""

    def __init__(self, overrides: dict[str, Price] | None = None) -> None:
        self._prices: dict[str, Price] = {**DEFAULT_PRICES, **(overrides or {})}

    def get(self, model: str | None) -> Price | None:
        if model is None:
            return None
        return self._prices.get(model)

    def cost(self, model: str | None, input_tokens: int, output_tokens: int) -> float | None:
        """Estimated USD cost, or ``None`` when the model has no known price."""
        price = self.get(model)
        if price is None:
            return None
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {name: price.model_dump() for name, price in sorted(self._prices.items())}
