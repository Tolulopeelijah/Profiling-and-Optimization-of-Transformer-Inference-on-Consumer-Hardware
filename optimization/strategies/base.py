"""
BaseStrategy — the contract every optimization strategy implements.
-------------------------------------------------------------------
A strategy is a self-contained, composable transformation of a model that
makes a measurable trade-off (latency / memory / throughput / quality).

To add a new optimization you implement this interface and decorate the class
with @register (see optimization/registry.py). The Pareto engine, CLI, and
config exporters then pick it up automatically — no other file needs editing.

Three responsibilities:
  1. apply()              — mutate a loaded model for the engine's combo sweep.
  2. is_available()       — declare whether this strategy can run on a device.
  3. contribute_to_plan() — translate the chosen variant into an OptimizationPlan
                            so exporters can emit vLLM / TRT-LLM / HF configs.

The optional sweep() runs the strategy's full standalone benchmark (every
variant across a grid) for analysis and reporting.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import torch

from optimization import runtime


@dataclass
class VariantResult:
    """
    Benchmark result for one concrete variant of a strategy
    (e.g. quantization=int8_dynamic, attention=sdpa@seq512).

    Strategies reuse this instead of redefining latency/throughput math.
    """

    label: str
    supported: bool = True
    skip_reason: str = ""
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    model_size_mb: float = 0.0
    tokens_generated: int = 0
    extra: dict = field(default_factory=dict)   # strategy-specific fields (e.g. compile_time_ms)

    @property
    def _stats(self) -> runtime.LatencyStats:
        return runtime.LatencyStats(self.latencies_ms, self.tokens_generated)

    @property
    def mean_latency_ms(self) -> float:
        return self._stats.mean

    @property
    def median_latency_ms(self) -> float:
        return self._stats.median

    @property
    def stdev_ms(self) -> float:
        return self._stats.stdev

    @property
    def throughput_tokens_per_sec(self) -> float:
        return self._stats.throughput_tps

    def to_dict(self) -> dict:
        d = {
            "label": self.label,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "model_size_mb": round(self.model_size_mb, 2),
            "tokens_generated": self.tokens_generated,
            **self._stats.as_dict(),
        }
        d.update(self.extra)
        return d


class BaseStrategy(ABC):
    """Abstract base for all optimization strategies."""

    #: Unique key used by the registry, CLI flags, and the engine.
    name: str = ""
    #: One-line human description shown in listings / docs.
    summary: str = ""
    #: Coarse trade-off axes this strategy moves, for UI/doc grouping.
    trade_offs: tuple[str, ...] = ()

    # -- engine integration ---------------------------------------------------
    @abstractmethod
    def apply(self, model: torch.nn.Module, tokenizer, **opts):
        """
        Return a (model, tokenizer) pair with this optimization applied.
        Must be a no-op-safe transformation: if the strategy cannot run on the
        current device it should warn and return the inputs unchanged.
        """
        raise NotImplementedError

    def is_available(self, device: torch.device) -> tuple[bool, str]:
        """(available, reason). Default: always available. Override to gate on
        hardware/library support (e.g. CUDA-only, requires auto-gptq)."""
        return True, ""

    # -- export integration ---------------------------------------------------
    def contribute_to_plan(self, plan, device: torch.device) -> None:
        """
        Mutate the shared OptimizationPlan to reflect the variant this strategy
        would deterministically pick on `device`. Default: no contribution.
        """
        return None

    # -- standalone analysis (optional) ---------------------------------------
    def sweep(self, model_source: str, input_text: str, **opts):
        """Run the full standalone benchmark sweep. Optional."""
        raise NotImplementedError(f"{self.name} does not implement a standalone sweep.")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Strategy {self.name!r}>"
