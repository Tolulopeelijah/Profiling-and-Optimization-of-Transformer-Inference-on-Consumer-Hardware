"""
KV Cache Optimization Strategy
--------------------------------
Applies and profiles KV caching on a generative (decoder-style) transformer model.
KV caching avoids recomputing key/value projections for past tokens on each
new token generation step, significantly reducing latency for autoregressive inference.

This module is designed to be used as one composable strategy within the
broader optimizer engine.

Requirements:
    pip install torch transformers

Usage (standalone):
    python kv_cache_strategy.py --m <model_path> --i "<input_text>"

Engine usage:
    from kv_cache_strategy import apply_kv_cache
    model, tokenizer = apply_kv_cache(model, tokenizer)
"""

import time
import statistics
import argparse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


def _resolve_default_inputs() -> tuple[Optional[str], Optional[str]]:
    try:
        from cli.window_terminal import model_path, input_
        return model_path, input_
    except Exception:
        return None, None


# ─── Config ───────────────────────────────────────────────────────────────────

WARMUP_RUNS    = 3
TIMED_RUNS     = 10
MAX_NEW_TOKENS = 50


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class KVCacheResult:
    """Holds profiling results for one KV cache configuration."""
    label: str
    latencies_ms: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0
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
        if self.mean_latency_ms == 0:
            return 0.0
        return self.tokens_generated / (self.mean_latency_ms / 1000)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "median_latency_ms": round(self.median_latency_ms, 3),
            "stdev_ms": round(self.stdev_ms, 3),
            "min_latency_ms": round(min(self.latencies_ms), 3),
            "max_latency_ms": round(max(self.latencies_ms), 3),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "tokens_generated": self.tokens_generated,
            "throughput_tokens_per_sec": round(self.throughput_tokens_per_sec, 2),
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
        print("[device] No GPU found — running on CPU.")
    return device


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ─── Model Loading ────────────────────────────────────────────────────────────

def is_decoder_only(config: AutoConfig) -> bool:
    decoder_only_types = {
        "gpt2", "gpt_neo", "gpt_neox", "gptj", "bloom",
        "llama", "mistral", "falcon", "opt", "phi", "gemma",
        "qwen2", "stablelm", "mpt",
    }
    model_type = getattr(config, "model_type", "").lower()
    return any(d in model_type for d in decoder_only_types)


def load_model_and_tokenizer(
    path: str,
    device: torch.device,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    resolved = Path(path)
    source = str(resolved) if resolved.exists() else path

    print(f"[loader] Loading model from : {source}")
    config = AutoConfig.from_pretrained(source)

    if not is_decoder_only(config):
        warnings.warn(
            f"[loader] Model type '{config.model_type}' may not be decoder-only. "
            "KV caching is designed for autoregressive generation.",
            stacklevel=2,
        )

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.float16 if device.type in ("cuda", "xpu") else torch.float32,
        device_map=device.type if device.type == "cuda" else None,
    )

    if device.type != "cuda":
        model = model.to(device)

    model.eval()
    print(f"[loader] Model type : {config.model_type}")
    print(f"[loader] Parameters : {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    return model, tokenizer


# ─── Input Preparation ────────────────────────────────────────────────────────

def prepare_prompt(raw_input: str, tokenizer: AutoTokenizer, device: torch.device) -> dict:
    if Path(raw_input).is_file():
        with open(raw_input) as f:
            prompt = f.read().strip()
    else:
        prompt = raw_input

    print(f"[input] Prompt : '{prompt[:80]}{'...' if len(prompt) > 80 else ''}'")
    tokens = tokenizer(prompt, return_tensors="pt")
    return {k: v.to(device) for k, v in tokens.items()}


# ─── KV Cache Profiling ───────────────────────────────────────────────────────

def run_single_generation(
    model: AutoModelForCausalLM,
    inputs: dict,
    device: torch.device,
    use_cache: bool,
    max_new_tokens: int,
) -> tuple[float, int]:
    sync(device)
    t0 = time.perf_counter()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            do_sample=False,
            pad_token_id=model.config.eos_token_id,
        )

    sync(device)
    latency_ms = (time.perf_counter() - t0) * 1000
    tokens_generated = output.shape[-1] - inputs["input_ids"].shape[-1]
    return latency_ms, tokens_generated


def measure_peak_memory(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    elif device.type == "mps":
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def reset_memory_stats(device: torch.device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()


def profile_kv_cache(
    model: AutoModelForCausalLM,
    inputs: dict,
    device: torch.device,
    use_cache: bool,
    label: str,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> KVCacheResult:
    result = KVCacheResult(label=label)

    print(f"\n[{label}] Warming up for {warmup_runs} runs...")
    for _ in range(warmup_runs):
        run_single_generation(model, inputs, device, use_cache, max_new_tokens)

    reset_memory_stats(device)

    print(f"[{label}] Profiling for {timed_runs} runs...")
    tokens_per_run = []
    for _ in range(timed_runs):
        latency_ms, tokens = run_single_generation(
            model, inputs, device, use_cache, max_new_tokens
        )
        result.latencies_ms.append(latency_ms)
        tokens_per_run.append(tokens)

    result.tokens_generated = int(statistics.mean(tokens_per_run))
    result.peak_memory_mb = measure_peak_memory(device)
    return result


# ─── Comparison & Recommendation ─────────────────────────────────────────────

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
        if self.without_cache.throughput_tokens_per_sec == 0:
            return 0.0
        return (
            (self.with_cache.throughput_tokens_per_sec - self.without_cache.throughput_tokens_per_sec)
            / self.without_cache.throughput_tokens_per_sec
        ) * 100

    def recommend(self) -> str:
        if self.latency_speedup >= 1.1:
            return (
                f"✅  Use KV cache — {self.latency_speedup:.2f}× faster "
                f"(+{self.memory_overhead_mb:.1f} MB memory overhead)."
            )
        elif self.latency_speedup < 0.95:
            return (
                "⚠️  KV cache is SLOWER on this model/device. "
                "Likely too small a context or unsupported architecture."
            )
        else:
            return (
                "➡️  KV cache shows marginal benefit. "
                "Memory overhead may not be worth it for short sequences."
            )

    def to_dict(self) -> dict:
        return {
            "without_cache": self.without_cache.to_dict(),
            "with_cache": self.with_cache.to_dict(),
            "latency_speedup": round(self.latency_speedup, 3),
            "memory_overhead_mb": round(self.memory_overhead_mb, 2),
            "throughput_gain_pct": round(self.throughput_gain_pct, 2),
            "recommendation": self.recommend(),
        }


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(comparison: KVCacheComparison):
    w = comparison.without_cache
    c = comparison.with_cache

    print("\n" + "=" * 65)
    print("  KV Cache Optimization Report")
    print("=" * 65)
    print(f"  {'Metric':<30} {'Without Cache':>15} {'With Cache':>15}")
    print("-" * 65)
    print(f"  {'Mean latency (ms)':<30} {w.mean_latency_ms:>15.3f} {c.mean_latency_ms:>15.3f}")
    print(f"  {'Median latency (ms)':<30} {w.median_latency_ms:>15.3f} {c.median_latency_ms:>15.3f}")
    print(f"  {'Std dev (ms)':<30} {w.stdev_ms:>15.3f} {c.stdev_ms:>15.3f}")
    print(f"  {'Throughput (tokens/sec)':<30} {w.throughput_tokens_per_sec:>15.2f} {c.throughput_tokens_per_sec:>15.2f}")
    print(f"  {'Peak memory (MB)':<30} {w.peak_memory_mb:>15.2f} {c.peak_memory_mb:>15.2f}")
    print("=" * 65)
    print(f"  Speedup          : {comparison.latency_speedup:.3f}×")
    print(f"  Throughput gain  : {comparison.throughput_gain_pct:+.2f}%")
    print(f"  Memory overhead  : {comparison.memory_overhead_mb:+.2f} MB")
    print("-" * 65)
    print(f"  Recommendation   : {comparison.recommend()}")
    print("=" * 65)


# ─── Full Strategy Runner (standalone) ───────────────────────────────────────

def run_kv_cache_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
) -> KVCacheComparison:
    """
    Full profiling sweep: runs with_cache vs without_cache and reports.
    Used for standalone analysis.
    Returns a KVCacheComparison for downstream consumption.
    """
    default_model_path, default_input = _resolve_default_inputs()
    _model_path = model_path_override or default_model_path
    _input = input_override or default_input
    if not _model_path or not _input:
        raise ValueError(
            "Missing model/input. Pass model_path_override and input_override, "
            "or run standalone with: python kv_cache_strategy.py --m <model> --i <input>"
        )

    device = resolve_device()
    model, tokenizer = load_model_and_tokenizer(_model_path, device)
    inputs = prepare_prompt(_input, tokenizer, device)

    result_no_cache = profile_kv_cache(
        model, inputs, device,
        use_cache=False, label="without_kv_cache",
        warmup_runs=warmup_runs, timed_runs=timed_runs,
        max_new_tokens=max_new_tokens,
    )
    result_with_cache = profile_kv_cache(
        model, inputs, device,
        use_cache=True, label="with_kv_cache",
        warmup_runs=warmup_runs, timed_runs=timed_runs,
        max_new_tokens=max_new_tokens,
    )

    comparison = KVCacheComparison(
        without_cache=result_no_cache,
        with_cache=result_with_cache,
    )
    print_report(comparison)
    return comparison


# ─── Engine Adapter ───────────────────────────────────────────────────────────

class _KVCacheEnabledModel(torch.nn.Module):
    """
    Thin wrapper that forces use_cache=True on every generate() call.

    Why a wrapper instead of patching model.config.use_cache?
    model.config.use_cache is a default hint, but callers can still override
    it by passing use_cache=False to generate(). This wrapper intercepts
    generate() directly, making the strategy's effect unconditional and
    explicit — exactly what the engine needs for a fair per-combo comparison.

    It also preserves the original model untouched so other strategies
    composing on top of this one see a clean nn.Module interface.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self._model = model
        # Expose config and other attributes the engine and profiler expect
        self.config = model.config

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        # Force KV cache on — override any caller-supplied value
        kwargs["use_cache"] = True
        return self._model.generate(*args, **kwargs)

    def __getattr__(self, name: str):
        # Transparent attribute delegation so the profiler can call
        # model.parameters(), model.eval(), etc. without knowing about the wrapper
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._model, name)


def apply_kv_cache(
    model: torch.nn.Module,
    tokenizer,
) -> tuple[torch.nn.Module, any]:
    """
    Engine-facing adapter. Signature: (model, tokenizer) → (model, tokenizer).

    Strategy:
      - KV caching is a generate()-time flag (use_cache=True), NOT a
        load-time option. No model reload is needed.
      - We also set model.config.use_cache = True as a belt-and-suspenders
        default so HuggingFace internals respect it too.
      - The model is wrapped in _KVCacheEnabledModel to make use_cache=True
        unconditional and robust to any caller overriding it.

    Note: KV cache is only meaningful for decoder-only (generative) models.
    For encoder models the wrapper is still applied harmlessly — generate()
    won't be called by the profiler on those anyway.
    """
    config = getattr(model, "config", None)

    # Check if architecture is decoder-only and warn if not
    if config is not None:
        decoder_only_types = {
            "gpt2", "gpt_neo", "gpt_neox", "gptj", "bloom",
            "llama", "mistral", "falcon", "opt", "phi", "gemma",
            "qwen2", "stablelm", "mpt",
        }
        model_type = getattr(config, "model_type", "").lower()
        is_decoder = any(d in model_type for d in decoder_only_types)

        if not is_decoder:
            warnings.warn(
                f"[apply_kv_cache] Model type '{model_type}' may not support "
                "KV caching. Strategy applied but may have no effect.",
                stacklevel=2,
            )

        # Set the config default so HuggingFace internals respect it
        config.use_cache = True

    print(f"[apply_kv_cache] KV cache enabled on {getattr(config, 'model_type', 'unknown')} model.")
    wrapped = _KVCacheEnabledModel(model)
    return wrapped, tokenizer


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path")
    parser.add_argument("--i", "-input",      dest="input_")
    args = parser.parse_args()
    run_kv_cache_strategy(
        model_path_override=args.model_path,
        input_override=args.input_,
    )
