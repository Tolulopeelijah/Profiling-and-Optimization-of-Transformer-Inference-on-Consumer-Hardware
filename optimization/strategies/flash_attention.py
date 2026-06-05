"""
Flash Attention Optimization Strategy
---------------------------------------
Profiles a transformer across attention kernels:
    eager (standard) → SDPA (torch built-in) → FlashAttention-2 (flash_attn)

FlashAttention is IO-aware: it tiles Q/K/V to stay in SRAM instead of round-
tripping HBM, giving sub-quadratic memory growth and large latency wins on long
sequences, with numerically equivalent outputs.

Engine usage:
    from optimization.strategies.flash_attention import apply_flash_attention
    model, tokenizer = apply_flash_attention(model, tokenizer)
"""

from __future__ import annotations

import argparse
import gc
import statistics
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


# ─── Backends ─────────────────────────────────────────────────────────────────
class AttentionBackend(str, Enum):
    EAGER = "eager"
    SDPA = "sdpa"
    FLASH2 = "flash_attention_2"


BACKEND_PRIORITY = [AttentionBackend.FLASH2, AttentionBackend.SDPA, AttentionBackend.EAGER]
FA2_MIN_COMPUTE_CAPABILITY = (8, 0)

WARMUP_RUNS = runtime.WARMUP_RUNS
TIMED_RUNS = runtime.TIMED_RUNS
MAX_NEW_TOKENS = runtime.MAX_NEW_TOKENS
SEQUENCE_LENGTHS = [128, 256, 512, 1024]

resolve_device = runtime.resolve_device
reset_memory = runtime.reset_memory
peak_memory_mb = runtime.peak_memory_mb
is_generative = runtime.is_generative


# ─── Result dataclasses ───────────────────────────────────────────────────────
@dataclass
class AttentionResult:
    backend: AttentionBackend
    sequence_length: int
    supported: bool = True
    skip_reason: str = ""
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
    def throughput_tokens_per_sec(self) -> float:
        return self._stats.throughput_tps

    def to_dict(self) -> dict:
        return {
            "backend": self.backend.value,
            "sequence_length": self.sequence_length,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            **self._stats.as_dict(),
        }


@dataclass
class FlashAttentionComparison:
    results: list[AttentionResult] = field(default_factory=list)

    def get(self, backend, sequence_length) -> Optional[AttentionResult]:
        for r in self.results:
            if r.backend == backend and r.sequence_length == sequence_length:
                return r
        return None

    def supported_results(self) -> list[AttentionResult]:
        return [r for r in self.results if r.supported and r.latencies_ms]

    def best_for_latency(self) -> Optional[AttentionResult]:
        return min(self.supported_results(), key=lambda r: r.mean_latency_ms, default=None)

    def best_for_memory(self) -> Optional[AttentionResult]:
        return min(self.supported_results(), key=lambda r: r.peak_memory_mb, default=None)

    def best_for_throughput(self) -> Optional[AttentionResult]:
        return max(self.supported_results(), key=lambda r: r.throughput_tokens_per_sec, default=None)

    def best_backend(self) -> AttentionBackend:
        present = {r.backend for r in self.supported_results()}
        for backend in BACKEND_PRIORITY:
            if backend in present:
                return backend
        return AttentionBackend.EAGER

    def pareto_metrics(self) -> list[dict]:
        metrics = []
        for r in self.supported_results():
            baseline = self.get(AttentionBackend.EAGER, r.sequence_length)
            base_lat = baseline.mean_latency_ms if baseline and baseline.latencies_ms else 1.0
            metrics.append({
                "strategy": f"attention:{r.backend.value}@seq{r.sequence_length}",
                "backend": r.backend.value,
                "sequence_length": r.sequence_length,
                "latency_ms": r.mean_latency_ms,
                "memory_mb": r.peak_memory_mb,
                "throughput_tps": r.throughput_tokens_per_sec,
                "cost_proxy": r.mean_latency_ms * r.peak_memory_mb,
                "speedup_vs_eager": base_lat / r.mean_latency_ms if r.mean_latency_ms > 0 else 0.0,
            })
        return metrics

    def to_dict(self) -> dict:
        def label(r):
            return f"{r.backend.value}@seq{r.sequence_length}" if r else None
        return {
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency": label(self.best_for_latency()),
                "best_memory": label(self.best_for_memory()),
                "best_throughput": label(self.best_for_throughput()),
            },
        }


# ─── Backend availability ─────────────────────────────────────────────────────
def check_flash2_available(device: torch.device) -> tuple[bool, str]:
    if device.type != "cuda":
        return False, f"FlashAttention-2 requires CUDA (current: {device.type})"
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < FA2_MIN_COMPUTE_CAPABILITY:
        return False, f"FlashAttention-2 requires Ampere+ (>=8.0), current: {major}.{minor}"
    import importlib.util
    if importlib.util.find_spec("flash_attn") is None:
        return False, "flash_attn not installed (pip install flash-attn --no-build-isolation)"
    return True, ""


def check_sdpa_available() -> tuple[bool, str]:
    if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return False, "SDPA requires PyTorch >= 2.0"
    return True, ""


def backend_availability(device: torch.device) -> dict:
    sdpa_ok, sdpa_reason = check_sdpa_available()
    fa2_ok, fa2_reason = check_flash2_available(device)
    return {
        AttentionBackend.EAGER: (True, ""),
        AttentionBackend.SDPA: (sdpa_ok, sdpa_reason),
        AttentionBackend.FLASH2: (fa2_ok, fa2_reason),
    }


# ─── Model loading ────────────────────────────────────────────────────────────
def load_model_for_backend(source, backend, device, generative, dtype) -> Optional[torch.nn.Module]:
    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
    try:
        model = loader.from_pretrained(
            source,
            torch_dtype=dtype,
            attn_implementation=backend.value,
            device_map=device.type if device.type == "cuda" else None,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"[flash_attention] load with {backend.value} failed: {exc}")
        return None
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    return model


# ─── Profile one backend × sequence length ────────────────────────────────────
def profile_one(source, backend, seq_len, device, tokenizer, raw_input,
                generative, dtype, warmup_runs, timed_runs, max_new_tokens) -> AttentionResult:
    result = AttentionResult(backend=backend, sequence_length=seq_len)
    print(f"\n[flash_attention] ── {backend.value} @ seq={seq_len} ──")

    reset_memory(device)
    model = load_model_for_backend(source, backend, device, generative, dtype)
    if model is None:
        result.supported = False
        result.skip_reason = "Model failed to load with this backend."
        print(f"  ⚠ Skipped: {result.skip_reason}")
        return result

    inputs = runtime.tokenize(tokenizer, raw_input, device, max_length=seq_len, pad_to_max=True)

    print(f"  Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        runtime.run_inference(model, inputs, device, generative=generative, max_new_tokens=max_new_tokens)

    reset_memory(device)

    print(f"  Profiling  ({timed_runs} runs)...")
    tokens_list = []
    for _ in range(timed_runs):
        latency, tokens = runtime.run_inference(
            model, inputs, device, generative=generative, max_new_tokens=max_new_tokens)
        result.latencies_ms.append(latency)
        tokens_list.append(tokens)

    result.peak_memory_mb = peak_memory_mb(device)
    result.tokens_generated = int(statistics.mean(tokens_list))
    print(f"  Mean latency : {result.mean_latency_ms:.2f} ms | "
          f"Peak memory: {result.peak_memory_mb:.1f} MB | "
          f"Throughput: {result.throughput_tokens_per_sec:.2f} tok/s")

    del model
    reset_memory(device)
    return result


# ─── Reporting ────────────────────────────────────────────────────────────────
def print_report(comparison: FlashAttentionComparison, sequence_lengths):
    print("\n" + "=" * 85)
    print("  Flash Attention Strategy Report")
    print("=" * 85)
    for seq_len in sequence_lengths:
        print(f"\n  Sequence length: {seq_len} tokens")
        print(f"  {'Backend':<22} {'Latency (ms)':>14} {'Memory (MB)':>13} "
              f"{'Throughput':>14} {'Speedup':>10}")
        print("  " + "-" * 75)
        eager = comparison.get(AttentionBackend.EAGER, seq_len)
        eager_lat = eager.mean_latency_ms if eager and eager.latencies_ms else 1.0
        for backend in AttentionBackend:
            r = comparison.get(backend, seq_len)
            if r is None:
                continue
            if not r.supported:
                print(f"  {backend.value:<22} {'-':>14} {'-':>13} {'-':>14} {'skip':>10}")
                continue
            speedup = eager_lat / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
            print(f"  {backend.value:<22} {r.mean_latency_ms:>14.2f} {r.peak_memory_mb:>13.1f} "
                  f"{r.throughput_tokens_per_sec:>13.2f} {speedup:>9.2f}x")
    print("\n" + "=" * 85)
    best_lat = comparison.best_for_latency()
    if best_lat:
        print(f"  Best latency -> {best_lat.backend.value} @ seq={best_lat.sequence_length} "
              f"({best_lat.mean_latency_ms:.2f} ms)")
    print("=" * 85)


# ─── Standalone sweep ─────────────────────────────────────────────────────────
def run_flash_attention_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    backends: Optional[list[AttentionBackend]] = None,
    sequence_lengths: Optional[list[int]] = None,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> FlashAttentionComparison:
    if not model_path_override or not input_override:
        raise ValueError("Pass model_path_override and input_override.")

    backends = backends or list(AttentionBackend)
    seq_lens = sequence_lengths or SEQUENCE_LENGTHS

    device = resolve_device()
    source = runtime.resolve_source(model_path_override)
    config = AutoConfig.from_pretrained(source)
    generative = is_generative(config)
    dtype = runtime.pick_dtype(device)
    print(f"[flash_attention] Model: {config.model_type} | dtype: {dtype}")

    availability = backend_availability(device)
    for backend, (ok, reason) in availability.items():
        print(f"  {backend.value:<22} : {'available' if ok else 'unavailable — ' + reason}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    runtime.ensure_pad_token(tokenizer)

    comparison = FlashAttentionComparison()
    for seq_len in seq_lens:
        for backend in backends:
            ok, reason = availability[backend]
            if not ok:
                comparison.results.append(AttentionResult(
                    backend=backend, sequence_length=seq_len, supported=False, skip_reason=reason))
                continue
            comparison.results.append(profile_one(
                source, backend, seq_len, device, tokenizer, input_override,
                generative, dtype, warmup_runs, timed_runs, max_new_tokens))

    print_report(comparison, seq_lens)
    return comparison


# ─── Engine adapter ───────────────────────────────────────────────────────────
def choose_backend(device: torch.device) -> AttentionBackend:
    availability = backend_availability(device)
    for backend in BACKEND_PRIORITY:
        if availability[backend][0]:
            return backend
    return AttentionBackend.EAGER


def apply_flash_attention(model: torch.nn.Module, tokenizer):
    """Engine adapter: reload with the best available attention kernel."""
    device = next(model.parameters()).device
    source = getattr(model.config, "name_or_path", "")
    if not source:
        warnings.warn("[apply_flash_attention] empty name_or_path — returning model unchanged.")
        return model, tokenizer

    generative = is_generative(model.config)
    dtype = next(model.parameters()).dtype
    chosen = choose_backend(device)
    print(f"[apply_flash_attention] Chose backend : {chosen.value} (device={device.type})")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    new_model = load_model_for_backend(source, chosen, device, generative, dtype)
    if new_model is None:
        warnings.warn(f"[apply_flash_attention] {chosen.value} failed. Falling back to eager.")
        new_model = load_model_for_backend(source, AttentionBackend.EAGER, device, generative, dtype)
    return new_model, tokenizer


# ─── Strategy registration ────────────────────────────────────────────────────
@register
class FlashAttentionStrategy(BaseStrategy):
    name = "flash_attention"
    summary = "Swap the attention kernel (eager → SDPA → FlashAttention-2) for IO-aware speedups."
    trade_offs = ("latency", "memory")

    def apply(self, model, tokenizer, **opts):
        return apply_flash_attention(model, tokenizer)

    def is_available(self, device):
        # eager always works; report the best obtainable backend.
        return True, ""

    def sweep(self, model_source, input_text, **opts):
        return run_flash_attention_strategy(model_source, input_text, **opts)

    def contribute_to_plan(self, plan, device):
        chosen = choose_backend(device)
        plan.attn_implementation = chosen.value
        plan.note(f"Attention backend: {chosen.value}.")


# ─── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path", required=True)
    parser.add_argument("--i", "-input", dest="input_", required=True)
    args = parser.parse_args()
    run_flash_attention_strategy(model_path_override=args.model_path, input_override=args.input_)
