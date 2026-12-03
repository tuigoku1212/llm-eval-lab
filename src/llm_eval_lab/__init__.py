"""llm-eval-lab: eval-driven development for LLM prompts."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llm-eval-lab")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0"

__all__ = ["__version__"]
