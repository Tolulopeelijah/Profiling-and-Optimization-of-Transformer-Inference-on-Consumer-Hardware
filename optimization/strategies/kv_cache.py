"""
KV Cache Optimization Strategy
--------------------------------
Profiles autoregressive generation with the key/value cache off vs on. KV
caching avoids recomputing past-token K/V projections on every decode step,
cutting per-token latency at the cost of cache memory that grows with sequence
length.

Engine usage:
    from optimization.strategies.kv_cache import apply_kv_cache
    model, tokenizer = apply_kv_cache(model, tokenizer)
"""

from __future__ import annotations

import argparse
import statistics
import warnings
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from optimization import runtime
from optimization.registry import register
from optimization.strategies.base import BaseStrategy


WARMUP_RUNS = runtime.WARMUP_RUNS
TIMED_RUNS = runtime.TIMED_RUNS
MAX_NEW_TOKENS = runtime.MAX_NEW_TOKENS

resolve_device = runtime.resolve_device
sync = runtime.sync
is_decoder_only = runtime.is_generative


# ─── Result dataclass ─────────────────────────────────────────────────────────
@dataclass
class KVCacheResult:
    label: str
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    tokens_generated: int = 0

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
        return {
            "label": self.label,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            **self._stats.as_dict(),
        }


@dataclass
class KVCacheComparison:
    without_cache: KVCacheResult
    with_cache: KVCacheResult

    @property
    def latency_speedup(self) -> float:
        if self.with_cache.mean_latency_ms == 0:
            return 0.0
        return self.without_cache.mean_latency_ms / self.with_cache.mean_latency_ms

    @property
    def memory_overhead_mb(self) -> float:
        return self.with_cache.peak_memory_mb - self.without_cache.peak_memory_mb

    @property
    def throughput_gain_pct(self) -> float:
        base = self.without_cache.throughput_tokens_per_sec
        if base == 0:
            return 0.0
        return (self.with_cache.throughput_tokens_per_sec - base) / base * 100

    def recommend(self) -> str:
        if self.latency_speedup >= 1.1:
            return (f"Use KV cache — {self.latency_speedup:.2f}x faster "
                    f"(+{self.memory_overhead_mb:.1f} MB overhead).")
        if self.latency_speedup < 0.95:
            return "KV cache is slower here — likely too-short context or unsupported arch."
        return "Marginal benefit — memory overhead may not be worth it for short sequences."

    def to_dict(self) -> dict:
        return {
            "without_cache": self.without_cache.to_dict(),
            "with_cache": self.with_cache.to_dict(),
            "latency_speedup": round(self.latency_speedup, 3),
            "memory_overhead_mb": round(self.memory_overhead_mb, 2),
            "throughput_gain_pct": round(self.throughput_gain_pct, 2),
            "recommendation": self.recommend(),
        }


# ─── Model loading ────────────────────────────────────────────────────────────
def load_model_and_tokenizer(path: str, device: torch.device):
    source = runtime.resolve_source(path)
    print(f"[loader] Loading model from : {source}")
    config = AutoConfig.from_pretrained(source)
    if not is_decoder_only(config):
        warnings.warn(f"[loader] '{config.model_type}' may not be decoder-only; "
                      "KV caching targets autoregressive generation.", stacklevel=2)

    tokenizer = AutoTokenizer.from_pretrained(source)
    runtime.ensure_pad_token(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.float16 if device.type in ("cuda", "xpu") else torch.float32,
        device_map=device.type if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    print(f"[loader] {config.model_type} | {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return model, tokenizer


# ─── Profiling ────────────────────────────────────────────────────────────────
def profile_kv_cache(model, inputs, device, use_cache, label,
                     warmup_runs=WARMUP_RUNS, timed_runs=TIMED_RUNS,
                     max_new_tokens=MAX_NEW_TOKENS) -> KVCacheResult:
    result = KVCacheResult(label=label)
    print(f"\n[{label}] Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        runtime.run_inference(model, inputs, device, generative=True,
                              max_new_tokens=max_new_tokens, use_cache=use_cache)

    runtime.reset_memory(device)

    print(f"[{label}] Profiling ({timed_runs} runs)...")
    tokens = []
    for _ in range(timed_runs):
        latency, t = runtime.run_inference(model, inputs, device, generative=True,
                                           max_new_tokens=max_new_tokens, use_cache=use_cache)
        result.latencies_ms.append(latency)
        tokens.append(t)

    result.tokens_generated = int(statistics.mean(tokens))
    result.peak_memory_mb = runtime.peak_memory_mb(device)
    return result


def print_report(comparison: KVCacheComparison):
    w, c = comparison.without_cache, comparison.with_cache
    print("\n" + "=" * 65)
    print("  KV Cache Optimization Report")
    print("=" * 65)
    print(f"  {'Metric':<30} {'Without Cache':>15} {'With Cache':>15}")
    print("-" * 65)
    print(f"  {'Mean latency (ms)':<30} {w.mean_latency_ms:>15.3f} {c.mean_latency_ms:>15.3f}")
    print(f"  {'Throughput (tok/s)':<30} {w.throughput_tokens_per_sec:>15.2f} {c.throughput_tokens_per_sec:>15.2f}")
    print(f"  {'Peak memory (MB)':<30} {w.peak_memory_mb:>15.2f} {c.peak_memory_mb:>15.2f}")
    print("=" * 65)
    print(f"  Speedup         : {comparison.latency_speedup:.3f}x")
    print(f"  Throughput gain : {comparison.throughput_gain_pct:+.2f}%")
    print(f"  Memory overhead : {comparison.memory_overhead_mb:+.2f} MB")
    print(f"  Recommendation  : {comparison.recommend()}")
    print("=" * 65)


# ─── Standalone sweep ─────────────────────────────────────────────────────────
def run_kv_cache_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
) -> KVCacheComparison:
    if not model_path_override or not input_override:
        raise ValueError("Pass model_path_override and input_override.")

    device = resolve_device()
    model, tokenizer = load_model_and_tokenizer(model_path_override, device)
    inputs = runtime.tokenize(tokenizer, input_override, device)

    no_cache = profile_kv_cache(model, inputs, device, False, "without_kv_cache",
                                warmup_runs, timed_runs, max_new_tokens)
    with_cache = profile_kv_cache(model, inputs, device, True, "with_kv_cache",
                                  warmup_runs, timed_runs, max_new_tokens)
    comparison = KVCacheComparison(without_cache=no_cache, with_cache=with_cache)
    print_report(comparison)
    return comparison


# ─── Engine adapter ───────────────────────────────────────────────────────────
class _KVCacheEnabledModel(torch.nn.Module):
    """
    Transparent wrapper forcing use_cache=True on generate(). A wrapper (rather
    than just setting config.use_cache) makes the strategy's effect unconditional
    even if a caller passes use_cache=False, which is what the engine needs for a
    fair per-combo comparison.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self._model = model
        self.config = model.config

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        kwargs["use_cache"] = True
        return self._model.generate(*args, **kwargs)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._model, name)


def apply_kv_cache(model: torch.nn.Module, tokenizer):
    """Engine adapter: force KV cache on (config + wrapper). No reload needed."""
    config = getattr(model, "config", None)
    if config is not None:
        if not is_decoder_only(config):
            warnings.warn(f"[apply_kv_cache] '{getattr(config, 'model_type', '?')}' may not "
                          "support KV caching; applied but may have no effect.", stacklevel=2)
        config.use_cache = True
    print(f"[apply_kv_cache] KV cache enabled on "
          f"{getattr(config, 'model_type', 'unknown')} model.")
    return _KVCacheEnabledModel(model), tokenizer


# ─── Strategy registration ────────────────────────────────────────────────────
@register
class KVCacheStrategy(BaseStrategy):
    name = "kv_cache"
    summary = "Cache past K/V projections to cut per-token decode latency (uses extra memory)."
    trade_offs = ("latency", "memory")

    def apply(self, model, tokenizer, **opts):
        return apply_kv_cache(model, tokenizer)

    def sweep(self, model_source, input_text, **opts):
        return run_kv_cache_strategy(model_source, input_text, **opts)

    def contribute_to_plan(self, plan, device):
        plan.kv_cache = True
        plan.note("KV cache enabled.")


# ─── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path", required=True)
    parser.add_argument("--i", "-input", dest="input_", required=True)
    args = parser.parse_args()
    run_kv_cache_strategy(model_path_override=args.model_path, input_override=args.input_)
