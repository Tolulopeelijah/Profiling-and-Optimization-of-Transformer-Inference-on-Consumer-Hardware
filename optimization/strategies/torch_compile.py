"""
Torch Compile Optimization Strategy
--------------------------------------
Profiles torch.compile() modes:
    eager (baseline) → default → reduce-overhead → max-autotune

torch.compile lowers the model through TorchDynamo/TorchInductor, fusing
operators and removing Python/launch overhead. Numerically equivalent to eager;
the first pass per mode pays a one-time compilation cost (captured in warmup).

Engine usage:
    from optimization.strategies.torch_compile import apply_torch_compile
    model, tokenizer = apply_torch_compile(model, tokenizer)
"""

from __future__ import annotations

import argparse
import statistics
import time
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from optimization import runtime
from optimization.registry import register
from optimization.strategies.base import BaseStrategy


# ─── Compile modes ────────────────────────────────────────────────────────────
class CompileMode(str, Enum):
    EAGER = "eager"
    DEFAULT = "default"
    REDUCE_OVERHEAD = "reduce-overhead"
    MAX_AUTOTUNE = "max-autotune"


MODE_PRIORITY = [CompileMode.REDUCE_OVERHEAD, CompileMode.DEFAULT,
                 CompileMode.MAX_AUTOTUNE, CompileMode.EAGER]
SLOW_MODES = {CompileMode.MAX_AUTOTUNE}

WARMUP_RUNS = 5   # higher: first warmup triggers compilation
TIMED_RUNS = runtime.TIMED_RUNS
MAX_NEW_TOKENS = runtime.MAX_NEW_TOKENS

resolve_device = runtime.resolve_device
reset_memory = runtime.reset_memory
peak_memory_mb = runtime.peak_memory_mb
is_generative = runtime.is_generative


# ─── Result dataclasses ───────────────────────────────────────────────────────
@dataclass
class CompileResult:
    mode: CompileMode
    supported: bool = True
    skip_reason: str = ""
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    tokens_generated: int = 0
    compile_time_ms: float = 0.0

    @property
    def _stats(self) -> runtime.LatencyStats:
        return runtime.LatencyStats(self.latencies_ms, self.tokens_generated)

    @property
    def mean_latency_ms(self) -> float:
        return self._stats.mean

    @property
    def throughput_tokens_per_sec(self) -> float:
        return self._stats.throughput_tps

    def to_dict(self) -> dict:
        return {
            "mode": self.mode.value,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "compile_time_ms": round(self.compile_time_ms, 1),
            **self._stats.as_dict(),
        }


@dataclass
class CompileComparison:
    baseline: CompileResult
    results: list[CompileResult] = field(default_factory=list)

    def supported_results(self) -> list[CompileResult]:
        return [r for r in self.results if r.supported and r.latencies_ms]

    def best_for_latency(self) -> Optional[CompileResult]:
        return min(self.supported_results(), key=lambda r: r.mean_latency_ms, default=None)

    def best_for_throughput(self) -> Optional[CompileResult]:
        return max(self.supported_results(), key=lambda r: r.throughput_tokens_per_sec, default=None)

    def best_for_memory(self) -> Optional[CompileResult]:
        return min(self.supported_results(), key=lambda r: r.peak_memory_mb, default=None)

    def pareto_metrics(self) -> list[dict]:
        return [{
            "strategy": f"torch_compile:{r.mode.value}",
            "mode": r.mode.value,
            "latency_ms": r.mean_latency_ms,
            "memory_mb": r.peak_memory_mb,
            "throughput_tps": r.throughput_tokens_per_sec,
            "compile_time_ms": r.compile_time_ms,
            "speedup_vs_eager": (self.baseline.mean_latency_ms / r.mean_latency_ms
                                 if r.mean_latency_ms > 0 else 0.0),
        } for r in self.supported_results()]

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency": self.best_for_latency().mode.value if self.best_for_latency() else None,
                "best_throughput": self.best_for_throughput().mode.value if self.best_for_throughput() else None,
                "best_memory": self.best_for_memory().mode.value if self.best_for_memory() else None,
            },
        }


# ─── Availability ─────────────────────────────────────────────────────────────
def check_compile_available(device: torch.device) -> tuple[bool, str]:
    if not hasattr(torch, "compile"):
        return False, "torch.compile requires PyTorch >= 2.0"
    if device.type == "mps":
        return True, "MPS has limited torch.compile support — results may vary"
    return True, ""


# ─── Model loading ────────────────────────────────────────────────────────────
def load_base_model(source, device, generative, dtype) -> torch.nn.Module:
    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
    model = loader.from_pretrained(
        source, torch_dtype=dtype,
        device_map=device.type if device.type == "cuda" else None)
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    return model


def compile_model(model, mode: CompileMode, fullgraph: bool = False):
    """Apply torch.compile(); returns (compiled_model, graph_capture_ms).
    Real kernel compilation is deferred to the first forward pass."""
    t0 = time.perf_counter()
    compiled = torch.compile(model, mode=mode.value, fullgraph=fullgraph)
    return compiled, (time.perf_counter() - t0) * 1000


# ─── Profile one mode ─────────────────────────────────────────────────────────
def profile_one_mode(source, mode, device, tokenizer, raw_input, generative,
                     dtype, warmup_runs, timed_runs, max_new_tokens) -> CompileResult:
    result = CompileResult(mode=mode)
    print(f"\n[torch_compile] ── {mode.value.upper()} ──")

    reset_memory(device)
    model = load_base_model(source, device, generative, dtype)
    inputs = runtime.tokenize(tokenizer, raw_input, device)

    if mode != CompileMode.EAGER:
        print(f"  Applying torch.compile(mode='{mode.value}') ...")
        try:
            model, result.compile_time_ms = compile_model(model, mode)
        except Exception as exc:  # noqa: BLE001
            result.supported = False
            result.skip_reason = f"torch.compile failed: {exc}"
            print(f"  ⚠ Skipped: {result.skip_reason}")
            del model
            reset_memory(device)
            return result

    print(f"  Warming up ({warmup_runs} runs — first pass compiles)...")
    for _ in range(warmup_runs):
        try:
            runtime.run_inference(model, inputs, device, generative=generative, max_new_tokens=max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            result.supported = False
            result.skip_reason = f"Compile warmup failed: {exc}"
            print(f"  ⚠ Failed during warmup: {exc}")
            del model
            reset_memory(device)
            return result

    reset_memory(device)
    print(f"  Profiling  ({timed_runs} runs)...")
    tokens = []
    for _ in range(timed_runs):
        latency, t = runtime.run_inference(model, inputs, device, generative=generative, max_new_tokens=max_new_tokens)
        result.latencies_ms.append(latency)
        tokens.append(t)

    result.peak_memory_mb = peak_memory_mb(device)
    result.tokens_generated = int(statistics.mean(tokens))
    print(f"  Mean latency : {result.mean_latency_ms:.2f} ms | "
          f"Throughput: {result.throughput_tokens_per_sec:.2f} tok/s")

    del model
    reset_memory(device)
    return result


def print_report(comparison: CompileComparison):
    b = comparison.baseline
    print("\n" + "=" * 85)
    print("  Torch Compile Strategy Report")
    print("=" * 85)
    print(f"  {'Mode':<20} {'Latency (ms)':>14} {'Throughput':>14} {'Speedup':>10} {'Compile (ms)':>14}")
    print("-" * 85)
    print(f"  {b.mode.value:<20} {b.mean_latency_ms:>14.2f} {b.throughput_tokens_per_sec:>13.2f} "
          f"{'1.00x':>10} {'-':>14}")
    for r in comparison.results:
        if r.mode == CompileMode.EAGER:
            continue
        if not r.supported:
            print(f"  {r.mode.value:<20} {'-':>14} {'-':>14} {'-':>10} {'skip':>14}")
            continue
        speedup = b.mean_latency_ms / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
        print(f"  {r.mode.value:<20} {r.mean_latency_ms:>14.2f} {r.throughput_tokens_per_sec:>13.2f} "
              f"{speedup:>9.2f}x {r.compile_time_ms:>13.1f}")
    print("=" * 85)
    best = comparison.best_for_latency()
    if best:
        print(f"  Best latency -> {best.mode.value} ({best.mean_latency_ms:.2f} ms)")
    print("=" * 85)


# ─── Standalone sweep ─────────────────────────────────────────────────────────
def run_torch_compile_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    modes: Optional[list[CompileMode]] = None,
    include_slow_modes: bool = False,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> CompileComparison:
    if not model_path_override or not input_override:
        raise ValueError("Pass model_path_override and input_override.")

    if modes is None:
        modes = [m for m in CompileMode if include_slow_modes or m not in SLOW_MODES]

    device = resolve_device()
    source = runtime.resolve_source(model_path_override)
    config = AutoConfig.from_pretrained(source)
    generative = is_generative(config)
    dtype = runtime.pick_dtype(device)
    print(f"[torch_compile] Model: {config.model_type} | dtype: {dtype}")

    ok, note = check_compile_available(device)
    if not ok:
        raise RuntimeError(f"[torch_compile] {note}")
    if note:
        warnings.warn(f"[torch_compile] {note}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    runtime.ensure_pad_token(tokenizer)

    results, baseline = [], None
    for mode in modes:
        result = profile_one_mode(source, mode, device, tokenizer, input_override,
                                  generative, dtype, warmup_runs, timed_runs, max_new_tokens)
        if mode == CompileMode.EAGER:
            baseline = result
        results.append(result)

    if baseline is None:
        baseline = CompileResult(mode=CompileMode.EAGER)
    comparison = CompileComparison(baseline=baseline, results=results)
    print_report(comparison)
    return comparison


# ─── Engine adapter ───────────────────────────────────────────────────────────
def apply_torch_compile(model: torch.nn.Module, tokenizer):
    """Engine adapter: wrap with torch.compile(reduce-overhead). No reload."""
    device = next(model.parameters()).device
    ok, note = check_compile_available(device)
    if not ok:
        warnings.warn(f"[apply_torch_compile] not available: {note}. Returning model unchanged.")
        return model, tokenizer
    if note:
        warnings.warn(f"[apply_torch_compile] {note}")

    mode = CompileMode.REDUCE_OVERHEAD
    print(f"[apply_torch_compile] torch.compile(mode='{mode.value}') on {device.type}.")
    try:
        return torch.compile(model, mode=mode.value, fullgraph=False), tokenizer
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"[apply_torch_compile] failed ({exc}). Returning model unchanged.")
        return model, tokenizer


# ─── Strategy registration ────────────────────────────────────────────────────
@register
class TorchCompileStrategy(BaseStrategy):
    name = "torch_compile"
    summary = "JIT-fuse the graph with torch.compile to cut Python/launch overhead."
    trade_offs = ("latency", "throughput")

    def apply(self, model, tokenizer, **opts):
        return apply_torch_compile(model, tokenizer)

    def is_available(self, device):
        return check_compile_available(device)

    def sweep(self, model_source, input_text, **opts):
        return run_torch_compile_strategy(model_source, input_text, **opts)

    def contribute_to_plan(self, plan, device):
        plan.torch_compile = CompileMode.REDUCE_OVERHEAD.value
        plan.note("torch.compile(mode='reduce-overhead').")


# ─── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path", required=True)
    parser.add_argument("--i", "-input", dest="input_", required=True)
    parser.add_argument("--slow", action="store_true", help="Include max-autotune mode")
    args = parser.parse_args()
    run_torch_compile_strategy(model_path_override=args.model_path,
                               input_override=args.input_, include_slow_modes=args.slow)
