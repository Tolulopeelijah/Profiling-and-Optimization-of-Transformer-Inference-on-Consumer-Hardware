"""
Torch Compile Optimization Strategy
--------------------------------------
Profiles a model across torch.compile() modes:
    No compile (eager) → default → reduce-overhead → max-autotune

torch.compile() lowers the model through TorchDynamo and TorchInductor,
fusing operators, eliminating Python overhead, and generating optimised
device kernels. It requires no model architecture changes and is numerically
equivalent to eager mode.

Key benefits:
    - 10–40% latency reduction on static-shape workloads (reduce-overhead)
    - Operator fusion reduces VRAM round-trips
    - max-autotune finds the best kernel configuration via autotuning

Requirements:
    pip install torch>=2.0 transformers

Notes:
    - First run per mode includes a one-time compilation cost (captured in warmup)
    - Dynamic shapes (vary batch/seq len) reduce compile benefits — use fullgraph=False
    - MPS and some CPU backends have limited compile support

Usage (standalone):
    python torch_compile_strategy.py --m <model_path> --i "<input_text>"

Engine usage:
    from torch_compile_strategy import apply_torch_compile
    model, tokenizer = apply_torch_compile(model, tokenizer)
"""

import gc
import time
import argparse
import statistics
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoConfig,
)


def _resolve_default_inputs() -> tuple[Optional[str], Optional[str]]:
    try:
        from cli.window_terminal import model_path, input_
        return model_path, input_
    except Exception:
        return None, None


# ─── Compile Modes ────────────────────────────────────────────────────────────

class CompileMode(str, Enum):
    EAGER            = "eager"            # baseline — no compile
    DEFAULT          = "default"          # balanced: good speedup, moderate compile time
    REDUCE_OVERHEAD  = "reduce-overhead"  # minimises Python/launch overhead — best for inference
    MAX_AUTOTUNE     = "max-autotune"     # exhaustive kernel search — longest compile, best runtime


# Mode priority for apply_torch_compile(): best inference speedup first
MODE_PRIORITY = [
    CompileMode.REDUCE_OVERHEAD,
    CompileMode.DEFAULT,
    CompileMode.MAX_AUTOTUNE,   # last — very long compile time, not always worth it
    CompileMode.EAGER,          # safe fallback
]

# Modes that are too slow to use in the engine's per-combo sweep by default
SLOW_MODES = {CompileMode.MAX_AUTOTUNE}


# ─── Config ───────────────────────────────────────────────────────────────────

WARMUP_RUNS    = 5    # higher than other strategies — first warmup triggers compilation
TIMED_RUNS     = 10
MAX_NEW_TOKENS = 50


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class CompileResult:
    mode: CompileMode
    supported: bool = True
    skip_reason: str = ""
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    tokens_generated: int = 0
    compile_time_ms: float = 0.0    # wall time of the compile step itself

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
            "mode": self.mode.value,
            "supported": self.supported,
            "skip_reason": self.skip_reason,
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "median_latency_ms": round(self.median_latency_ms, 3),
            "stdev_ms": round(self.stdev_ms, 3),
            "min_latency_ms": round(min(self.latencies_ms), 3) if self.latencies_ms else 0,
            "max_latency_ms": round(max(self.latencies_ms), 3) if self.latencies_ms else 0,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "tokens_generated": self.tokens_generated,
            "throughput_tokens_per_sec": round(self.throughput_tokens_per_sec, 2),
            "compile_time_ms": round(self.compile_time_ms, 1),
        }


@dataclass
class CompileComparison:
    baseline: CompileResult                      # EAGER (no compile)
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
        metrics = []
        for r in self.supported_results():
            metrics.append({
                "strategy": f"torch_compile:{r.mode.value}",
                "mode": r.mode.value,
                "latency_ms": r.mean_latency_ms,
                "memory_mb": r.peak_memory_mb,
                "throughput_tps": r.throughput_tokens_per_sec,
                "compile_time_ms": r.compile_time_ms,
                "speedup_vs_eager": (
                    self.baseline.mean_latency_ms / r.mean_latency_ms
                    if r.mean_latency_ms > 0 else 0.0
                ),
            })
        return metrics

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency":    self.best_for_latency().mode.value if self.best_for_latency() else None,
                "best_throughput": self.best_for_throughput().mode.value if self.best_for_throughput() else None,
                "best_memory":     self.best_for_memory().mode.value if self.best_for_memory() else None,
            },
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


# ─── Architecture Detection ───────────────────────────────────────────────────

def is_generative(config: AutoConfig) -> bool:
    decoder_only = {
        "gpt2", "gpt_neo", "gpt_neox", "gptj", "bloom", "llama",
        "mistral", "falcon", "opt", "phi", "gemma", "qwen2", "mpt",
    }
    return any(d in config.model_type.lower() for d in decoder_only)


# ─── Compile Support Check ────────────────────────────────────────────────────

def check_compile_available(device: torch.device) -> tuple[bool, str]:
    """
    torch.compile requires PyTorch >= 2.0.
    MPS has limited Inductor support — warn but don't block.
    """
    if not hasattr(torch, "compile"):
        return False, "torch.compile requires PyTorch >= 2.0"
    if device.type == "mps":
        return True, "MPS has limited torch.compile support — results may vary"
    return True, ""


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_base_model(
    source: str,
    device: torch.device,
    generative: bool,
    dtype: torch.dtype,
) -> torch.nn.Module:
    """Load a fresh uncompiled model."""
    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
    model = loader.from_pretrained(
        source,
        torch_dtype=dtype,
        device_map=device.type if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    return model


# ─── Input Preparation ────────────────────────────────────────────────────────

def prepare_inputs(
    raw_input: str,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> dict:
    if Path(raw_input).is_file():
        with open(raw_input) as f:
            prompt = f.read().strip()
    else:
        prompt = raw_input

    tokens = tokenizer(prompt, return_tensors="pt")
    return {k: v.to(device) for k, v in tokens.items()}


# ─── Inference Runner ─────────────────────────────────────────────────────────

def run_inference(
    model: torch.nn.Module,
    inputs: dict,
    device: torch.device,
    generative: bool,
    max_new_tokens: int,
) -> tuple[float, int]:
    sync(device)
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

    sync(device)
    return (time.perf_counter() - t0) * 1000, tokens_out


# ─── Compile One Mode ─────────────────────────────────────────────────────────

def compile_model(
    model: torch.nn.Module,
    mode: CompileMode,
    fullgraph: bool = False,
) -> tuple[torch.nn.Module, float]:
    """
    Apply torch.compile() with the given mode.
    Returns (compiled_model, compile_wall_time_ms).

    fullgraph=False (default) allows graph breaks — safer for transformer
    models with dynamic control flow (e.g. generate() loops).
    fullgraph=True gives more aggressive fusion but may fail on complex models.
    """
    t0 = time.perf_counter()
    compiled = torch.compile(model, mode=mode.value, fullgraph=fullgraph)
    compile_ms = (time.perf_counter() - t0) * 1000
    # Note: actual compilation is deferred to the first forward pass.
    # compile_ms here captures only the graph capture overhead.
    return compiled, compile_ms


# ─── Profile One Mode ─────────────────────────────────────────────────────────

def profile_one_mode(
    source: str,
    mode: CompileMode,
    device: torch.device,
    tokenizer: AutoTokenizer,
    raw_input: str,
    generative: bool,
    dtype: torch.dtype,
    warmup_runs: int,
    timed_runs: int,
    max_new_tokens: int,
) -> CompileResult:
    result = CompileResult(mode=mode)
    label = mode.value
    print(f"\n[torch_compile] ── {label.upper()} ──")

    # Fresh model load per mode — avoids compiled state leaking between modes
    reset_memory(device)
    model = load_base_model(source, device, generative, dtype)
    inputs = prepare_inputs(raw_input, tokenizer, device)

    if mode == CompileMode.EAGER:
        # Baseline — no compile step
        result.compile_time_ms = 0.0
        print("  Mode: eager (no compile) — baseline")
    else:
        print(f"  Applying torch.compile(mode='{label}') ...")
        try:
            model, result.compile_time_ms = compile_model(model, mode)
            print(f"  Graph capture done in {result.compile_time_ms:.1f} ms "
                  "(actual kernel compile happens on first forward pass)")
        except Exception as e:
            result.supported = False
            result.skip_reason = f"torch.compile failed: {e}"
            print(f"  ⚠ Skipped: {result.skip_reason}")
            del model
            reset_memory(device)
            return result

    # Warmup — first pass triggers the real JIT compilation for non-eager modes
    print(f"  Warming up ({warmup_runs} runs — first pass compiles kernels)...")
    for _ in range(warmup_runs):
        try:
            run_inference(model, inputs, device, generative, max_new_tokens)
        except Exception as e:
            result.supported = False
            result.skip_reason = f"Compile warmup failed: {e}"
            print(f"  ⚠ Failed during warmup: {e}")
            del model
            reset_memory(device)
            return result

    reset_memory(device)

    # Timed runs
    print(f"  Profiling  ({timed_runs} runs)...")
    tokens_list = []
    for _ in range(timed_runs):
        latency, tokens = run_inference(model, inputs, device, generative, max_new_tokens)
        result.latencies_ms.append(latency)
        tokens_list.append(tokens)

    result.peak_memory_mb = peak_memory_mb(device)
    result.tokens_generated = int(statistics.mean(tokens_list))

    print(f"  Mean latency : {result.mean_latency_ms:.2f} ms")
    print(f"  Peak memory  : {result.peak_memory_mb:.1f} MB")
    print(f"  Throughput   : {result.throughput_tokens_per_sec:.2f} tokens/sec")

    del model
    reset_memory(device)
    return result


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(comparison: CompileComparison):
    b = comparison.baseline

    print("\n" + "=" * 85)
    print("  Torch Compile Strategy Report")
    print("=" * 85)
    print(
        f"  {'Mode':<20} {'Latency (ms)':>14} {'Memory (MB)':>13} "
        f"{'Throughput':>14} {'Speedup':>10} {'Compile (ms)':>14}"
    )
    print("-" * 85)

    # Baseline row
    print(
        f"  {b.mode.value:<20} {b.mean_latency_ms:>14.2f} "
        f"{b.peak_memory_mb:>13.1f} {b.throughput_tokens_per_sec:>13.2f} "
        f"{'1.00×':>10} {'—':>14}"
    )

    for r in comparison.results:
        if r.mode == CompileMode.EAGER:
            continue
        if not r.supported:
            print(f"  {r.mode.value:<20} {'—':>14} {'—':>13} {'—':>14} {'—':>10} {'⚠ skip':>14}")
            continue
        speedup = b.mean_latency_ms / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
        print(
            f"  {r.mode.value:<20} {r.mean_latency_ms:>14.2f} "
            f"{r.peak_memory_mb:>13.1f} {r.throughput_tokens_per_sec:>13.2f} "
            f"{speedup:>9.2f}× {r.compile_time_ms:>13.1f}"
        )

    print("=" * 85)
    best_lat = comparison.best_for_latency()
    best_thr = comparison.best_for_throughput()

    print("\n  Recommendations:")
    if best_lat:
        print(f"  🚀 Best latency    → {best_lat.mode.value} ({best_lat.mean_latency_ms:.2f} ms)")
    if best_thr:
        print(f"  ⚡ Best throughput  → {best_thr.mode.value} ({best_thr.throughput_tokens_per_sec:.2f} tok/s)")
    print(
        "\n  Note: compile_time_ms is graph-capture overhead only. "
        "Kernel JIT cost appears in the first warmup pass and is excluded from timed runs."
    )
    print("=" * 85)


# ─── Full Strategy Runner (standalone) ───────────────────────────────────────

def run_torch_compile_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    modes: Optional[list[CompileMode]] = None,
    include_slow_modes: bool = False,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> CompileComparison:
    """
    Full profiling sweep across compile modes.
    Used for standalone analysis. Returns CompileComparison with Pareto-ready metrics.

    Args:
        include_slow_modes: set True to include max-autotune (very long compile time)
    """
    default_model_path, default_input = _resolve_default_inputs()
    _model_path = model_path_override or default_model_path
    _input = input_override or default_input
    if not _model_path or not _input:
        raise ValueError(
            "Missing model/input. Pass model_path_override and input_override, "
            "or run standalone with: python torch_compile_strategy.py --m <model> --i <input>"
        )

    if modes is None:
        modes = [m for m in CompileMode if include_slow_modes or m not in SLOW_MODES]

    device = resolve_device()
    source = str(Path(_model_path)) if Path(_model_path).exists() else _model_path
    config = AutoConfig.from_pretrained(source)
    generative = is_generative(config)
    dtype = torch.float16 if device.type in ("cuda", "xpu", "mps") else torch.float32

    print(f"[torch_compile] Model type : {config.model_type} ({'generative' if generative else 'encoder'})")
    print(f"[torch_compile] dtype      : {dtype}")

    compile_ok, compile_note = check_compile_available(device)
    if not compile_ok:
        raise RuntimeError(f"[torch_compile] {compile_note}")
    if compile_note:
        warnings.warn(f"[torch_compile] {compile_note}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results  = []
    baseline = None

    for mode in modes:
        result = profile_one_mode(
            source, mode, device, tokenizer,
            _input, generative, dtype,
            warmup_runs, timed_runs, max_new_tokens,
        )
        if mode == CompileMode.EAGER:
            baseline = result
        results.append(result)

    if baseline is None:
        baseline = CompileResult(mode=CompileMode.EAGER)

    comparison = CompileComparison(baseline=baseline, results=results)
    print_report(comparison)
    return comparison


# ─── Engine Adapter ───────────────────────────────────────────────────────────

def apply_torch_compile(
    model: torch.nn.Module,
    tokenizer,
) -> tuple[torch.nn.Module, any]:
    """
    Engine-facing adapter. Signature: (model, tokenizer) → (model, tokenizer).

    Strategy:
      - torch.compile() wraps the model in-place — no reload needed.
        Unlike flash attention or quantization, the compiled wrapper is a
        transparent nn.Module decorator over the same weights.
      - We use CompileMode.REDUCE_OVERHEAD, which minimises Python dispatch
        and kernel launch overhead. This is the best default for inference
        on static input shapes (fixed batch size and sequence length).
      - fullgraph=False is used to allow graph breaks inside generate() loops,
        which prevents compilation failures on complex autoregressive models.
      - The first warmup call in the engine's profile_combos() will trigger
        the real kernel compilation — this is expected and correct.

    Note: max-autotune is intentionally excluded here because its compilation
    time (minutes) would make the engine's per-combo sweep impractical.
    Use run_torch_compile_strategy(include_slow_modes=True) for that analysis.
    """
    device = next(model.parameters()).device

    # Check availability
    compile_ok, compile_note = check_compile_available(device)
    if not compile_ok:
        warnings.warn(
            f"[apply_torch_compile] torch.compile not available: {compile_note}. "
            "Returning model unchanged."
        )
        return model, tokenizer

    if compile_note:
        warnings.warn(f"[apply_torch_compile] {compile_note}")

    mode = CompileMode.REDUCE_OVERHEAD
    print(
        f"[apply_torch_compile] Applying torch.compile(mode='{mode.value}', fullgraph=False) "
        f"on {device.type}. Kernel compilation occurs on first forward pass."
    )

    try:
        compiled_model = torch.compile(model, mode=mode.value, fullgraph=False)
    except Exception as e:
        warnings.warn(
            f"[apply_torch_compile] torch.compile failed ({e}). "
            "Returning original model unchanged."
        )
        return model, tokenizer

    return compiled_model, tokenizer


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path",    dest="model_path")
    parser.add_argument("--i", "-input",          dest="input_")
    parser.add_argument(
        "--slow", action="store_true",
        help="Include max-autotune mode (very long compile time)"
    )
    args = parser.parse_args()
    run_torch_compile_strategy(
        model_path_override=args.model_path,
        input_override=args.input_,
        include_slow_modes=args.slow,
    )
