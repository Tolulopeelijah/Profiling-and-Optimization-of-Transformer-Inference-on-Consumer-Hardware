"""
Quantization Optimization Strategy
-------------------------------------
Profiles a model across multiple quantization levels:
    FP32 → FP16 → BF16 → INT8 (dynamic) → INT8 (static) → INT4 (bitsandbytes)

Each level is profiled for latency, memory, and throughput.
Results feed into the Pareto engine for multi-objective recommendation.

Requirements:
    pip install torch transformers bitsandbytes optimum

Usage (standalone):
    python quantization_strategy.py
    (model_path and input_ come from cli.window_terminal)
"""

import gc
import argparse
import time
import statistics
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import torch
import torch.quantization as tq
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoConfig,
    BitsAndBytesConfig,
)

def _resolve_default_inputs() -> tuple[Optional[str], Optional[str]]:
    try:
        from cli.window_terminal import model_path, input_
        return model_path, input_
    except Exception:
        return None, None


# ─── Quantization Levels ──────────────────────────────────────────────────────

class QuantLevel(str, Enum):
    FP32       = "fp32"         # baseline, no quantization
    FP16       = "fp16"         # half precision
    BF16       = "bf16"         # brain float (better training stability, similar inference)
    INT8_DYN   = "int8_dynamic" # dynamic quantization (CPU-friendly, no calibration needed)
    INT8_STATIC = "int8_static" # static quantization (needs calibration data)
    INT4_BNB   = "int4_bnb"    # 4-bit via bitsandbytes (CUDA only)
    INT8_BNB   = "int8_bnb"    # 8-bit via bitsandbytes (CUDA only)


# Levels that require CUDA
CUDA_ONLY_LEVELS = {QuantLevel.INT4_BNB, QuantLevel.INT8_BNB}

# Levels that require bitsandbytes
BNB_LEVELS = {QuantLevel.INT4_BNB, QuantLevel.INT8_BNB}

# Theoretical memory multiplier relative to FP32 (for reporting context)
MEMORY_MULTIPLIER = {
    QuantLevel.FP32:        1.00,
    QuantLevel.FP16:        0.50,
    QuantLevel.BF16:        0.50,
    QuantLevel.INT8_DYN:    0.25,
    QuantLevel.INT8_STATIC: 0.25,
    QuantLevel.INT8_BNB:    0.25,
    QuantLevel.INT4_BNB:    0.125,
}


# ─── Config ───────────────────────────────────────────────────────────────────

WARMUP_RUNS    = 3
TIMED_RUNS     = 10
MAX_NEW_TOKENS = 50


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class QuantResult:
    level: QuantLevel
    supported: bool = True              # False if level not supported on current device
    skip_reason: str = ""
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    model_size_mb: float = 0.0
    tokens_generated: int = 0

    @property
    def mean_latency_ms(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def median_latency_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def stdev_ms(self) -> float:
        return statistics.stdev(self.latencies_ms) if len(self.latencies_ms) > 1 else 0.0

    @property
    def throughput_tokens_per_sec(self) -> float:
        if self.mean_latency_ms == 0 or self.tokens_generated == 0:
            return 0.0
        return self.tokens_generated / (self.mean_latency_ms / 1000)

    def to_dict(self) -> dict:
        return {
            "level": self.level.value,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "median_latency_ms": round(self.median_latency_ms, 3),
            "stdev_ms": round(self.stdev_ms, 3),
            "min_latency_ms": round(min(self.latencies_ms), 3) if self.latencies_ms else 0,
            "max_latency_ms": round(max(self.latencies_ms), 3) if self.latencies_ms else 0,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "model_size_mb": round(self.model_size_mb, 2),
            "throughput_tokens_per_sec": round(self.throughput_tokens_per_sec, 2),
            "theoretical_memory_reduction": f"{(1 - MEMORY_MULTIPLIER[self.level]) * 100:.0f}%",
        }


@dataclass
class QuantComparison:
    baseline: QuantResult                        # FP32
    results: list[QuantResult] = field(default_factory=list)

    def pareto_metrics(self) -> list[dict]:
        """
        Returns metrics formatted for the Pareto engine.
        Each dict has objectives that the Pareto engine minimises/maximises.
        """
        metrics = []
        for r in self.results:
            if not r.supported or not r.latencies_ms:
                continue
            metrics.append({
                "strategy": f"quantization:{r.level.value}",
                "latency_ms": r.mean_latency_ms,           # minimise
                "memory_mb": r.peak_memory_mb,             # minimise
                "throughput_tps": r.throughput_tokens_per_sec,  # maximise
                # cost proxy: lower latency × lower memory = cheaper cloud run
                "cost_proxy": r.mean_latency_ms * r.peak_memory_mb,  # minimise
                "speedup_vs_baseline": (
                    self.baseline.mean_latency_ms / r.mean_latency_ms
                    if r.mean_latency_ms > 0 else 0.0
                ),
                "memory_saving_mb": self.baseline.peak_memory_mb - r.peak_memory_mb,
            })
        return metrics

    def best_for_latency(self) -> Optional[QuantResult]:
        supported = [r for r in self.results if r.supported and r.latencies_ms]
        return min(supported, key=lambda r: r.mean_latency_ms, default=None)

    def best_for_memory(self) -> Optional[QuantResult]:
        supported = [r for r in self.results if r.supported and r.latencies_ms]
        return min(supported, key=lambda r: r.peak_memory_mb, default=None)

    def best_for_throughput(self) -> Optional[QuantResult]:
        supported = [r for r in self.results if r.supported and r.latencies_ms]
        return max(supported, key=lambda r: r.throughput_tokens_per_sec, default=None)

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency": self.best_for_latency().level.value if self.best_for_latency() else None,
                "best_memory": self.best_for_memory().level.value if self.best_for_memory() else None,
                "best_throughput": self.best_for_throughput().level.value if self.best_for_throughput() else None,
            }
        }


# ─── Device Setup ─────────────────────────────────────────────────────────────

def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[device] NVIDIA GPU : {props.name} ({props.total_memory / 1e9:.1f} GB)")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu")
        print("[device] Intel XPU detected.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[device] Apple MPS detected.")
    else:
        device = torch.device("cpu")
        print("[device] No GPU — running on CPU.")
    return device


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_memory(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()


def peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    elif device.type == "mps":
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


# ─── Model Architecture Detection ─────────────────────────────────────────────

def is_generative(config: AutoConfig) -> bool:
    """Decoder-only models use generate(); others use forward()."""
    decoder_only = {
        "gpt2", "gpt_neo", "gpt_neox", "gptj", "bloom", "llama",
        "mistral", "falcon", "opt", "phi", "gemma", "qwen2", "mpt",
    }
    return any(d in config.model_type.lower() for d in decoder_only)


def get_model_size_mb(model: torch.nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


# ─── Model Loading per Quant Level ────────────────────────────────────────────

def load_model_for_level(
    source: str,
    level: QuantLevel,
    device: torch.device,
    generative: bool,
) -> Optional[torch.nn.Module]:
    """
    Load model with quantization applied at load time (for BNB levels)
    or after loading (for torch-native levels).
    Returns None if level is not supported.
    """

    # ── BitsAndBytes levels (load-time quantization, CUDA only) ──
    if level in BNB_LEVELS:
        if device.type != "cuda":
            return None  # bitsandbytes requires CUDA

        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            warnings.warn("[quantization] bitsandbytes not installed. pip install bitsandbytes")
            return None

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=(level == QuantLevel.INT4_BNB),
            load_in_8bit=(level == QuantLevel.INT8_BNB),
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,    # nested quantization for extra memory saving
            bnb_4bit_quant_type="nf4",         # NormalFloat4 — better than fp4 for LLMs
        )
        loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
        model = loader.from_pretrained(
            source,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model.eval()
        return model

    # ── Dtype-based levels (FP32, FP16, BF16) ──
    dtype_map = {
        QuantLevel.FP32: torch.float32,
        QuantLevel.FP16: torch.float16,
        QuantLevel.BF16: torch.bfloat16,
    }

    if level in dtype_map:
        dtype = dtype_map[level]

        # BF16 not supported on all hardware
        if level == QuantLevel.BF16 and not torch.cuda.is_bf16_supported() and device.type == "cuda":
            return None

        loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
        model = loader.from_pretrained(source, torch_dtype=dtype)
        model = model.to(device)
        model.eval()
        return model

    # ── INT8 Dynamic (torch.quantization, CPU-friendly) ──
    if level == QuantLevel.INT8_DYN:
        loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
        model = loader.from_pretrained(source, torch_dtype=torch.float32)
        model.eval()
        # Dynamic quantization converts Linear layers to INT8 at runtime
        model = tq.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )
        # Dynamic quant runs on CPU — move there intentionally
        return model.to("cpu")

    # ── INT8 Static (requires calibration data) ──
    if level == QuantLevel.INT8_STATIC:
        # Static quantization needs representative calibration data and
        # per-layer observer insertion — complex to do correctly for arbitrary
        # transformer architectures without the original training code.
        # We return None here and mark as unsupported with a clear reason.
        # Full static quant support can be added via Optimum + ONNX export.
        warnings.warn(
            "[quantization] INT8 static quantization requires calibration data "
            "and architecture-specific observer insertion. Skipping — use "
            "Intel's Neural Compressor or HuggingFace Optimum for this."
        )
        return None

    return None


# ─── Input Preparation ────────────────────────────────────────────────────────

def prepare_inputs(
    raw_input: str,
    tokenizer: AutoTokenizer,
    device: torch.device,
    for_dynamic_quant: bool = False,
) -> dict:
    if Path(raw_input).is_file():
        with open(raw_input) as f:
            prompt = f.read().strip()
    else:
        prompt = raw_input

    tokens = tokenizer(prompt, return_tensors="pt")
    # Dynamic quant runs on CPU
    target_device = "cpu" if for_dynamic_quant else device
    return {k: v.to(target_device) for k, v in tokens.items()}


# ─── Inference Runner ─────────────────────────────────────────────────────────

def run_inference(
    model: torch.nn.Module,
    inputs: dict,
    device: torch.device,
    generative: bool,
    max_new_tokens: int,
) -> tuple[float, int]:
    """Single inference pass. Returns (latency_ms, tokens_generated)."""
    actual_device = next(model.parameters()).device
    sync(actual_device)
    t0 = time.perf_counter()

    with torch.no_grad():
        if generative:
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                do_sample=False,
                pad_token_id=model.config.eos_token_id,
            )
            tokens_out = output.shape[-1] - inputs["input_ids"].shape[-1]
        else:
            output = model(**inputs)
            tokens_out = inputs["input_ids"].shape[-1]

    sync(actual_device)
    return (time.perf_counter() - t0) * 1000, tokens_out


# ─── Profile One Level ────────────────────────────────────────────────────────

def profile_one_level(
    source: str,
    level: QuantLevel,
    device: torch.device,
    tokenizer: AutoTokenizer,
    raw_input: str,
    generative: bool,
    warmup_runs: int,
    timed_runs: int,
    max_new_tokens: int,
) -> QuantResult:
    result = QuantResult(level=level)

    print(f"\n[quantization] ── {level.value.upper()} ──")

    # Skip CUDA-only levels on non-CUDA devices
    if level in CUDA_ONLY_LEVELS and device.type != "cuda":
        result.supported = False
        result.skip_reason = f"{level.value} requires CUDA (current device: {device.type})"
        print(f"  ⚠ Skipped: {result.skip_reason}")
        return result

    # Load model with this quantization level
    reset_memory(device)
    model = load_model_for_level(source, level, device, generative)

    if model is None:
        result.supported = False
        result.skip_reason = "Not supported on this device/configuration."
        print(f"  ⚠ Skipped: {result.skip_reason}")
        return result

    result.model_size_mb = get_model_size_mb(model)
    print(f"  Model size : {result.model_size_mb:.1f} MB")

    # Prepare inputs — dynamic quant runs on CPU
    on_cpu = level == QuantLevel.INT8_DYN
    actual_device = torch.device("cpu") if on_cpu else device
    inputs = prepare_inputs(raw_input, tokenizer, actual_device, for_dynamic_quant=on_cpu)

    # Warmup
    print(f"  Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        run_inference(model, inputs, actual_device, generative, max_new_tokens)

    # Reset memory before timed runs
    reset_memory(actual_device)

    # Timed runs
    print(f"  Profiling  ({timed_runs} runs)...")
    tokens_list = []
    for _ in range(timed_runs):
        latency, tokens = run_inference(
            model, inputs, actual_device, generative, max_new_tokens
        )
        result.latencies_ms.append(latency)
        tokens_list.append(tokens)

    result.peak_memory_mb = peak_memory_mb(actual_device)
    result.tokens_generated = int(statistics.mean(tokens_list))

    print(f"  Mean latency : {result.mean_latency_ms:.2f} ms")
    print(f"  Peak memory  : {result.peak_memory_mb:.1f} MB")
    print(f"  Throughput   : {result.throughput_tokens_per_sec:.2f} tokens/sec")

    # Free model before next level to avoid OOM
    del model
    reset_memory(device)

    return result


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(comparison: QuantComparison):
    b = comparison.baseline

    header = f"  {'Level':<15} {'Latency (ms)':>14} {'Memory (MB)':>13} {'Throughput':>14} {'Speedup':>10} {'Supported':>10}"
    print("\n" + "=" * 80)
    print("  Quantization Strategy Report")
    print("=" * 80)
    print(header)
    print("-" * 80)

    # Print baseline first
    print(
        f"  {b.level.value:<15} {b.mean_latency_ms:>14.2f} "
        f"{b.peak_memory_mb:>13.1f} {b.throughput_tokens_per_sec:>13.2f} "
        f"{'1.00×':>10} {'✅':>10}"
    )

    for r in comparison.results:
        if r.level == QuantLevel.FP32:
            continue
        if not r.supported:
            print(f"  {r.level.value:<15} {'—':>14} {'—':>13} {'—':>14} {'—':>10} {'⚠ skip':>10}")
            continue
        speedup = b.mean_latency_ms / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
        print(
            f"  {r.level.value:<15} {r.mean_latency_ms:>14.2f} "
            f"{r.peak_memory_mb:>13.1f} {r.throughput_tokens_per_sec:>13.2f} "
            f"{speedup:>9.2f}× {'✅':>10}"
        )

    print("=" * 80)

    best_lat = comparison.best_for_latency()
    best_mem = comparison.best_for_memory()
    best_thr = comparison.best_for_throughput()

    print("\n  Recommendations:")
    if best_lat:
        print(f"  🚀 Best latency   → {best_lat.level.value.upper()} ({best_lat.mean_latency_ms:.2f} ms)")
    if best_mem:
        print(f"  💾 Best memory    → {best_mem.level.value.upper()} ({best_mem.peak_memory_mb:.1f} MB)")
    if best_thr:
        print(f"  ⚡ Best throughput → {best_thr.level.value.upper()} ({best_thr.throughput_tokens_per_sec:.2f} tok/s)")
    print("=" * 80)


# ─── Main Entry Point ─────────────────────────────────────────────────────────

def run_quantization_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    levels: Optional[list[QuantLevel]] = None,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> QuantComparison:
    """
    Entry point for the optimizer engine.
    Profiles all requested quantization levels and returns a QuantComparison
    with Pareto-ready metrics.
    """
    default_model_path, default_input = _resolve_default_inputs()
    _model_path = model_path_override or default_model_path
    _input = input_override or default_input
    if not _model_path or not _input:
        raise ValueError(
            "Missing model/input. Use function overrides or run with: "
            "python optimization/Quantization.py --m <model_path_or_hf_id> --i <input_text_or_file>"
        )

    # Default: run all levels
    if levels is None:
        levels = list(QuantLevel)

    device    = resolve_device()
    source    = str(Path(_model_path)) if Path(_model_path).exists() else _model_path
    config    = AutoConfig.from_pretrained(source)
    generative = is_generative(config)

    print(f"[quantization] Model type : {config.model_type} ({'generative' if generative else 'encoder'})")

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []
    baseline = None

    for level in levels:
        result = profile_one_level(
            source, level, device, tokenizer,
            _input, generative, warmup_runs, timed_runs, max_new_tokens,
        )
        if level == QuantLevel.FP32:
            baseline = result
        results.append(result)

    # Fallback baseline if FP32 was skipped
    if baseline is None:
        baseline = QuantResult(level=QuantLevel.FP32)

    comparison = QuantComparison(baseline=baseline, results=results)
    print_report(comparison)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path")
    parser.add_argument("--i", "-input", dest="input_")
    args = parser.parse_args()
    run_quantization_strategy(model_path_override=args.model_path, input_override=args.input_)