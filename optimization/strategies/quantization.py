"""
Quantization Optimization Strategy
-------------------------------------
Profiles a model across quantization levels, trading numerical precision for
memory and (often) latency:

    FP32 → FP16 → BF16                      (dtype casting — universal)
    INT8 dynamic                            (torch.quantization — CPU friendly)
    INT8 / INT4 bitsandbytes                (load-time, CUDA)
    GPTQ / AWQ (4-bit)                      (calibrated weight-only, CUDA)
    FP8 (e4m3)                              (Hopper/Ada tensor cores)
    INT8 W8A8 (SmoothQuant-style)           (weight + activation, CUDA)

Each level is benchmarked for latency, memory, and throughput; results feed the
Pareto engine and the config exporters. Levels that need unavailable hardware or
libraries skip gracefully with a clear reason rather than crashing.

Engine usage:
    from optimization.strategies.quantization import apply_quantization
    model, tokenizer = apply_quantization(model, tokenizer)
"""

from __future__ import annotations

import argparse
import gc
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch
import torch.quantization as tq
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from optimization import runtime
from optimization.registry import register
from optimization.strategies.base import BaseStrategy


# ─── Quantization Levels ──────────────────────────────────────────────────────
class QuantLevel(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8_DYN = "int8_dynamic"
    INT8_STATIC = "int8_static"
    INT8_BNB = "int8_bnb"
    INT4_BNB = "int4_bnb"
    GPTQ = "gptq"
    AWQ = "awq"
    FP8 = "fp8"
    INT8_W8A8 = "int8_w8a8"


# Levels apply_quantization() will auto-pick from, best memory saving first.
# Calibration/pre-quantized-only levels (GPTQ/AWQ/FP8/W8A8/INT8_STATIC) are
# excluded here — they are valid *recommendations* (see the sweep + exporters)
# but cannot be produced from an arbitrary fp32 checkpoint on the fly.
LEVEL_PRIORITY = [
    QuantLevel.INT4_BNB,
    QuantLevel.INT8_BNB,
    QuantLevel.BF16,
    QuantLevel.FP16,
    QuantLevel.INT8_DYN,
    QuantLevel.FP32,
]

CUDA_ONLY_LEVELS = {
    QuantLevel.INT4_BNB, QuantLevel.INT8_BNB,
    QuantLevel.GPTQ, QuantLevel.AWQ, QuantLevel.FP8, QuantLevel.INT8_W8A8,
}
BNB_LEVELS = {QuantLevel.INT4_BNB, QuantLevel.INT8_BNB}
# Levels that require calibration data or a pre-quantized checkpoint.
CALIBRATION_LEVELS = {QuantLevel.INT8_STATIC, QuantLevel.GPTQ, QuantLevel.AWQ, QuantLevel.INT8_W8A8}

MEMORY_MULTIPLIER = {
    QuantLevel.FP32: 1.000,
    QuantLevel.FP16: 0.500,
    QuantLevel.BF16: 0.500,
    QuantLevel.INT8_DYN: 0.250,
    QuantLevel.INT8_STATIC: 0.250,
    QuantLevel.INT8_BNB: 0.250,
    QuantLevel.INT8_W8A8: 0.250,
    QuantLevel.INT4_BNB: 0.125,
    QuantLevel.GPTQ: 0.125,
    QuantLevel.AWQ: 0.125,
    QuantLevel.FP8: 0.500,
}

# Bit width per level, for plan/export metadata.
QUANT_BITS = {
    QuantLevel.INT8_DYN: 8, QuantLevel.INT8_STATIC: 8, QuantLevel.INT8_BNB: 8,
    QuantLevel.INT8_W8A8: 8, QuantLevel.INT4_BNB: 4, QuantLevel.GPTQ: 4,
    QuantLevel.AWQ: 4, QuantLevel.FP8: 8,
}


# ─── Config ───────────────────────────────────────────────────────────────────
WARMUP_RUNS = runtime.WARMUP_RUNS
TIMED_RUNS = runtime.TIMED_RUNS
MAX_NEW_TOKENS = runtime.MAX_NEW_TOKENS

# Re-exported so existing imports keep working.
resolve_device = runtime.resolve_device
sync = runtime.sync
reset_memory = runtime.reset_memory
peak_memory_mb = runtime.peak_memory_mb
is_generative = runtime.is_generative
get_model_size_mb = runtime.model_size_mb


# ─── Result Dataclasses ───────────────────────────────────────────────────────
@dataclass
class QuantResult:
    level: QuantLevel
    supported: bool = True
    skip_reason: str = ""
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    model_size_mb: float = 0.0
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
            "level": self.level.value,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "model_size_mb": round(self.model_size_mb, 2),
            "theoretical_memory_reduction": f"{(1 - MEMORY_MULTIPLIER[self.level]) * 100:.0f}%",
            **self._stats.as_dict(),
        }


@dataclass
class QuantComparison:
    baseline: QuantResult
    results: list[QuantResult] = field(default_factory=list)

    def _supported(self) -> list[QuantResult]:
        return [r for r in self.results if r.supported and r.latencies_ms]

    def pareto_metrics(self) -> list[dict]:
        metrics = []
        for r in self._supported():
            metrics.append({
                "strategy": f"quantization:{r.level.value}",
                "latency_ms": r.mean_latency_ms,
                "memory_mb": r.peak_memory_mb,
                "throughput_tps": r.throughput_tokens_per_sec,
                "cost_proxy": r.mean_latency_ms * r.peak_memory_mb,
                "speedup_vs_baseline": (
                    self.baseline.mean_latency_ms / r.mean_latency_ms
                    if r.mean_latency_ms > 0 else 0.0
                ),
                "memory_saving_mb": self.baseline.peak_memory_mb - r.peak_memory_mb,
            })
        return metrics

    def best_for_latency(self) -> Optional[QuantResult]:
        return min(self._supported(), key=lambda r: r.mean_latency_ms, default=None)

    def best_for_memory(self) -> Optional[QuantResult]:
        return min(self._supported(), key=lambda r: r.peak_memory_mb, default=None)

    def best_for_throughput(self) -> Optional[QuantResult]:
        return max(self._supported(), key=lambda r: r.throughput_tokens_per_sec, default=None)

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency": self.best_for_latency().level.value if self.best_for_latency() else None,
                "best_memory": self.best_for_memory().level.value if self.best_for_memory() else None,
                "best_throughput": self.best_for_throughput().level.value if self.best_for_throughput() else None,
            },
        }


# ─── Library availability probes ──────────────────────────────────────────────
def _lib_available(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def _fp8_capable(device: torch.device) -> bool:
    """FP8 tensor cores: Ada (8.9) and Hopper (9.0+)."""
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) >= (8, 9)


def level_support(level: QuantLevel, device: torch.device) -> tuple[bool, str]:
    """(supported, reason) for a level on a device — used by sweep + apply."""
    if level in CUDA_ONLY_LEVELS and device.type != "cuda":
        return False, f"{level.value} requires CUDA (current: {device.type})"
    if level in BNB_LEVELS and not _lib_available("bitsandbytes"):
        return False, "bitsandbytes not installed (pip install bitsandbytes)"
    if level == QuantLevel.GPTQ and not (_lib_available("auto_gptq") or _lib_available("gptqmodel")):
        return False, "auto-gptq / gptqmodel not installed"
    if level == QuantLevel.AWQ and not _lib_available("awq"):
        return False, "autoawq not installed (pip install autoawq)"
    if level == QuantLevel.FP8 and not _fp8_capable(device):
        return False, "FP8 requires Ada/Hopper GPU (compute >= 8.9)"
    if level == QuantLevel.INT8_W8A8 and not _lib_available("llmcompressor"):
        return False, "INT8 W8A8 needs llm-compressor + calibration (pip install llmcompressor)"
    if level == QuantLevel.INT8_STATIC:
        return False, "INT8 static needs calibration — use Optimum / Neural Compressor"
    if level == QuantLevel.BF16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return False, "bf16 not supported on this GPU"
    return True, ""


# ─── Model loading per level ──────────────────────────────────────────────────
def load_model_for_level(
    source: str,
    level: QuantLevel,
    device: torch.device,
    generative: bool,
) -> Optional[torch.nn.Module]:
    """Load `source` with `level` applied, or None if unsupported here."""
    supported, _ = level_support(level, device)
    if not supported:
        return None

    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification

    # ── bitsandbytes (load-time, CUDA) ───────────────────────────────────────
    if level in BNB_LEVELS:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=(level == QuantLevel.INT4_BNB),
            load_in_8bit=(level == QuantLevel.INT8_BNB),
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = loader.from_pretrained(source, quantization_config=bnb_config, device_map="auto")
        model.eval()
        return model

    # ── dtype casts (FP32 / FP16 / BF16) ─────────────────────────────────────
    dtype_map = {
        QuantLevel.FP32: torch.float32,
        QuantLevel.FP16: torch.float16,
        QuantLevel.BF16: torch.bfloat16,
    }
    if level in dtype_map:
        model = loader.from_pretrained(source, torch_dtype=dtype_map[level]).to(device)
        model.eval()
        return model

    # ── INT8 dynamic (torch.quantization, CPU) ───────────────────────────────
    if level == QuantLevel.INT8_DYN:
        model = loader.from_pretrained(source, torch_dtype=torch.float32)
        model.eval()
        model = tq.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        return model.to("cpu")

    # ── GPTQ / AWQ / FP8 (pre-quantized checkpoints or calibration) ──────────
    # These load a checkpoint that is *already* quantized in the target scheme,
    # or trigger calibration. We attempt the load and skip gracefully on error.
    if level in (QuantLevel.GPTQ, QuantLevel.AWQ, QuantLevel.FP8, QuantLevel.INT8_W8A8):
        try:
            model = loader.from_pretrained(source, device_map="auto")
            model.eval()
            return model
        except Exception as exc:  # noqa: BLE001 - report and skip
            warnings.warn(f"[quantization] {level.value} load failed: {exc}")
            return None

    return None


# ─── Inference (delegated to runtime) ─────────────────────────────────────────
def run_inference(model, inputs, device, generative, max_new_tokens):
    return runtime.run_inference(
        model, inputs, device, generative=generative, max_new_tokens=max_new_tokens
    )


# ─── Profile one level ────────────────────────────────────────────────────────
def profile_one_level(
    source, level, device, tokenizer, raw_input, generative,
    warmup_runs, timed_runs, max_new_tokens,
) -> QuantResult:
    result = QuantResult(level=level)
    print(f"\n[quantization] ── {level.value.upper()} ──")

    supported, reason = level_support(level, device)
    if not supported:
        result.supported = False
        result.skip_reason = reason
        print(f"  ⚠ Skipped: {reason}")
        return result

    reset_memory(device)
    model = load_model_for_level(source, level, device, generative)
    if model is None:
        result.supported = False
        result.skip_reason = "Not supported on this device/configuration."
        print(f"  ⚠ Skipped: {result.skip_reason}")
        return result

    result.model_size_mb = get_model_size_mb(model)
    print(f"  Model size : {result.model_size_mb:.1f} MB")

    on_cpu = level == QuantLevel.INT8_DYN
    actual_device = torch.device("cpu") if on_cpu else device
    inputs = runtime.tokenize(tokenizer, raw_input, actual_device)

    print(f"  Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        run_inference(model, inputs, actual_device, generative, max_new_tokens)

    reset_memory(actual_device)

    print(f"  Profiling  ({timed_runs} runs)...")
    tokens_list = []
    for _ in range(timed_runs):
        latency, tokens = run_inference(model, inputs, actual_device, generative, max_new_tokens)
        result.latencies_ms.append(latency)
        tokens_list.append(tokens)

    result.peak_memory_mb = peak_memory_mb(actual_device)
    result.tokens_generated = int(sum(tokens_list) / len(tokens_list))

    print(f"  Mean latency : {result.mean_latency_ms:.2f} ms")
    print(f"  Peak memory  : {result.peak_memory_mb:.1f} MB")
    print(f"  Throughput   : {result.throughput_tokens_per_sec:.2f} tokens/sec")

    del model
    reset_memory(device)
    return result


# ─── Reporting ────────────────────────────────────────────────────────────────
def print_report(comparison: QuantComparison):
    b = comparison.baseline
    print("\n" + "=" * 80)
    print("  Quantization Strategy Report")
    print("=" * 80)
    print(f"  {'Level':<15} {'Latency (ms)':>14} {'Memory (MB)':>13} "
          f"{'Throughput':>14} {'Speedup':>10} {'Supported':>10}")
    print("-" * 80)
    print(f"  {b.level.value:<15} {b.mean_latency_ms:>14.2f} {b.peak_memory_mb:>13.1f} "
          f"{b.throughput_tokens_per_sec:>13.2f} {'1.00x':>10} {'yes':>10}")

    for r in comparison.results:
        if r.level == QuantLevel.FP32:
            continue
        if not r.supported:
            print(f"  {r.level.value:<15} {'-':>14} {'-':>13} {'-':>14} {'-':>10} {'skip':>10}")
            continue
        speedup = b.mean_latency_ms / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
        print(f"  {r.level.value:<15} {r.mean_latency_ms:>14.2f} {r.peak_memory_mb:>13.1f} "
              f"{r.throughput_tokens_per_sec:>13.2f} {speedup:>9.2f}x {'yes':>10}")

    print("=" * 80)
    best_lat = comparison.best_for_latency()
    best_mem = comparison.best_for_memory()
    best_thr = comparison.best_for_throughput()
    print("\n  Recommendations:")
    if best_lat:
        print(f"  Best latency    -> {best_lat.level.value.upper()} ({best_lat.mean_latency_ms:.2f} ms)")
    if best_mem:
        print(f"  Best memory     -> {best_mem.level.value.upper()} ({best_mem.peak_memory_mb:.1f} MB)")
    if best_thr:
        print(f"  Best throughput -> {best_thr.level.value.upper()} ({best_thr.throughput_tokens_per_sec:.2f} tok/s)")
    print("=" * 80)


# ─── Standalone sweep ─────────────────────────────────────────────────────────
def run_quantization_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    levels: Optional[list[QuantLevel]] = None,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> QuantComparison:
    """Full profiling sweep across quantization levels."""
    if not model_path_override or not input_override:
        raise ValueError("Pass model_path_override and input_override.")

    if levels is None:
        levels = list(QuantLevel)

    device = resolve_device()
    source = runtime.resolve_source(model_path_override)
    config = AutoConfig.from_pretrained(source)
    generative = is_generative(config)
    print(f"[quantization] Model type : {config.model_type} "
          f"({'generative' if generative else 'encoder'})")

    tokenizer = AutoTokenizer.from_pretrained(source)
    runtime.ensure_pad_token(tokenizer)

    results, baseline = [], None
    for level in levels:
        result = profile_one_level(
            source, level, device, tokenizer, input_override,
            generative, warmup_runs, timed_runs, max_new_tokens,
        )
        if level == QuantLevel.FP32:
            baseline = result
        results.append(result)

    if baseline is None:
        baseline = QuantResult(level=QuantLevel.FP32)

    comparison = QuantComparison(baseline=baseline, results=results)
    print_report(comparison)
    return comparison


# ─── Engine adapter ───────────────────────────────────────────────────────────
def choose_level(device: torch.device) -> QuantLevel:
    """First level in LEVEL_PRIORITY that is supported on `device`."""
    for level in LEVEL_PRIORITY:
        supported, _ = level_support(level, device)
        if supported:
            return level
    return QuantLevel.FP32


def apply_quantization(model: torch.nn.Module, tokenizer):
    """
    Engine adapter: (model, tokenizer) -> (model, tokenizer).
    Reloads the checkpoint at the best supported precision for this device.
    """
    device = next(model.parameters()).device
    source = getattr(model.config, "name_or_path", "")
    if not source:
        warnings.warn("[apply_quantization] empty name_or_path — returning model unchanged.")
        return model, tokenizer

    generative = is_generative(model.config)
    chosen = choose_level(device)
    print(f"[apply_quantization] Chose level : {chosen.value} "
          f"(device={device.type}, memory reduction="
          f"{(1 - MEMORY_MULTIPLIER[chosen]) * 100:.0f}%)")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    new_model = load_model_for_level(source, chosen, device, generative)
    if new_model is None:
        warnings.warn(f"[apply_quantization] {chosen.value} load failed. Falling back to FP32.")
        new_model = load_model_for_level(source, QuantLevel.FP32, device, generative)
    return new_model, tokenizer


# ─── Strategy registration ────────────────────────────────────────────────────
@register
class QuantizationStrategy(BaseStrategy):
    name = "quantization"
    summary = "Trade numerical precision for memory/throughput (fp16→int4, GPTQ, AWQ, FP8, W8A8)."
    trade_offs = ("memory", "throughput", "quality")

    def apply(self, model, tokenizer, **opts):
        return apply_quantization(model, tokenizer)

    def is_available(self, device):
        return True, ""   # always: worst case it casts dtype / stays fp32

    def sweep(self, model_source, input_text, **opts):
        return run_quantization_strategy(model_source, input_text, **opts)

    def contribute_to_plan(self, plan, device):
        chosen = choose_level(device)
        plan.quantization = None if chosen in (QuantLevel.FP32, QuantLevel.FP16, QuantLevel.BF16) else chosen.value
        plan.quant_bits = QUANT_BITS.get(chosen)
        if chosen == QuantLevel.BF16:
            plan.dtype = "bfloat16"
        elif chosen == QuantLevel.FP32:
            plan.dtype = "float32"
        else:
            plan.dtype = "float16"
        if chosen in (QuantLevel.GPTQ, QuantLevel.AWQ):
            plan.quant_group_size = 128
        plan.note(f"Quantization: {chosen.value} (mem≈{(1 - MEMORY_MULTIPLIER[chosen]) * 100:.0f}% reduction).")


# ─── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path", required=True)
    parser.add_argument("--i", "-input", dest="input_", required=True)
    args = parser.parse_args()
    run_quantization_strategy(model_path_override=args.model_path, input_override=args.input_)
