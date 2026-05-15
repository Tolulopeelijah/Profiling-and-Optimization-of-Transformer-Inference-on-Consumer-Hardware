"""
Flash Attention Optimization Strategy
---------------------------------------
Profiles a transformer model across attention kernel variants:
    Standard (eager) → SDPA (torch built-in) → FlashAttention-2 (flash_attn lib)

Flash Attention rewrites the attention computation to be IO-aware — it tiles
the Q/K/V matrices to stay in SRAM rather than repeatedly reading/writing from
HBM, dramatically reducing memory bandwidth usage for long sequences.

Key benefits:
    - Sub-quadratic memory usage w.r.t sequence length
    - Significant latency reduction for long sequences (>512 tokens)
    - No change to model outputs (numerically equivalent)

Requirements:
    pip install torch transformers
    pip install flash-attn --no-build-isolation   # optional, CUDA + Ampere+ only

Usage (standalone):
    python flash_attention_strategy.py --m <model_path> --i "<input_text>"

Engine usage:
    from flash_attention_strategy import apply_flash_attention
    model, tokenizer = apply_flash_attention(model, tokenizer)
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


# ─── Attention Backend Enum ───────────────────────────────────────────────────

class AttentionBackend(str, Enum):
    EAGER  = "eager"
    SDPA   = "sdpa"
    FLASH2 = "flash_attention_2"


# Backend priority order: best first
BACKEND_PRIORITY = [AttentionBackend.FLASH2, AttentionBackend.SDPA, AttentionBackend.EAGER]

CUDA_ONLY_BACKENDS = {AttentionBackend.FLASH2}
FA2_MIN_COMPUTE_CAPABILITY = (8, 0)


# ─── Config ───────────────────────────────────────────────────────────────────

WARMUP_RUNS    = 3
TIMED_RUNS     = 10
MAX_NEW_TOKENS = 50
SEQUENCE_LENGTHS = [128, 256, 512, 1024]


# ─── Result Dataclasses ───────────────────────────────────────────────────────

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
            "backend": self.backend.value,
            "sequence_length": self.sequence_length,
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
        }


@dataclass
class FlashAttentionComparison:
    results: list[AttentionResult] = field(default_factory=list)

    def get(self, backend: AttentionBackend, sequence_length: int) -> Optional[AttentionResult]:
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

    def best_backend(self) -> Optional[AttentionBackend]:
        """
        Return the highest-priority backend that has at least one supported result.
        Priority: FLASH2 > SDPA > EAGER.
        Used by apply_flash_attention() to pick the backend for model mutation.
        """
        supported_backends = {r.backend for r in self.supported_results()}
        for backend in BACKEND_PRIORITY:
            if backend in supported_backends:
                return backend
        return AttentionBackend.EAGER  # safe fallback

    def pareto_metrics(self) -> list[dict]:
        metrics = []
        for r in self.supported_results():
            baseline = self.get(AttentionBackend.EAGER, r.sequence_length)
            baseline_latency = baseline.mean_latency_ms if baseline and baseline.latencies_ms else 1.0
            metrics.append({
                "strategy": f"attention:{r.backend.value}@seq{r.sequence_length}",
                "backend": r.backend.value,
                "sequence_length": r.sequence_length,
                "latency_ms": r.mean_latency_ms,
                "memory_mb": r.peak_memory_mb,
                "throughput_tps": r.throughput_tokens_per_sec,
                "cost_proxy": r.mean_latency_ms * r.peak_memory_mb,
                "speedup_vs_eager": (
                    baseline_latency / r.mean_latency_ms if r.mean_latency_ms > 0 else 0.0
                ),
            })
        return metrics

    def to_dict(self) -> dict:
        return {
            "results": [r.to_dict() for r in self.results],
            "pareto_metrics": self.pareto_metrics(),
            "recommendations": {
                "best_latency": (
                    f"{self.best_for_latency().backend.value}@"
                    f"seq{self.best_for_latency().sequence_length}"
                    if self.best_for_latency() else None
                ),
                "best_memory": (
                    f"{self.best_for_memory().backend.value}@"
                    f"seq{self.best_for_memory().sequence_length}"
                    if self.best_for_memory() else None
                ),
                "best_throughput": (
                    f"{self.best_for_throughput().backend.value}@"
                    f"seq{self.best_for_throughput().sequence_length}"
                    if self.best_for_throughput() else None
                ),
            },
        }


# ─── Device & Hardware Checks ─────────────────────────────────────────────────

def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[device] NVIDIA GPU : {props.name} ({props.total_memory / 1e9:.1f} GB)")
        print(f"         Compute    : {props.major}.{props.minor}")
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


def check_flash2_available(device: torch.device) -> tuple[bool, str]:
    if device.type != "cuda":
        return False, f"FlashAttention-2 requires CUDA (current: {device.type})"
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < FA2_MIN_COMPUTE_CAPABILITY:
        return False, (
            f"FlashAttention-2 requires Ampere+ GPU (compute ≥ 8.0), "
            f"current: {major}.{minor}"
        )
    try:
        import flash_attn  # noqa: F401
        return True, ""
    except ImportError:
        return False, (
            "flash_attn not installed. "
            "Install with: pip install flash-attn --no-build-isolation"
        )


def check_sdpa_available() -> tuple[bool, str]:
    if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return False, "SDPA requires PyTorch >= 2.0"
    return True, ""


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


# ─── Model Loading per Backend ────────────────────────────────────────────────

def load_model_for_backend(
    source: str,
    backend: AttentionBackend,
    device: torch.device,
    generative: bool,
    dtype: torch.dtype,
) -> Optional[torch.nn.Module]:
    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
    attn_impl = backend.value

    try:
        model = loader.from_pretrained(
            source,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            device_map=device.type if device.type == "cuda" else None,
        )
    except Exception as e:
        warnings.warn(f"[flash_attention] Failed to load with {attn_impl}: {e}")
        return None

    if device.type != "cuda":
        model = model.to(device)

    model.eval()
    return model


# ─── Input Generation ─────────────────────────────────────────────────────────

def prepare_inputs_at_length(
    tokenizer: AutoTokenizer,
    raw_input: str,
    target_length: int,
    device: torch.device,
) -> dict:
    if Path(raw_input).is_file():
        with open(raw_input) as f:
            prompt = f.read().strip()
    else:
        prompt = raw_input

    tokens = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=target_length,
        padding="max_length",
        truncation=True,
    )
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


# ─── Profile One Backend at One Sequence Length ───────────────────────────────

def profile_one(
    source: str,
    backend: AttentionBackend,
    sequence_length: int,
    device: torch.device,
    tokenizer: AutoTokenizer,
    raw_input: str,
    generative: bool,
    dtype: torch.dtype,
    warmup_runs: int,
    timed_runs: int,
    max_new_tokens: int,
) -> AttentionResult:
    result = AttentionResult(backend=backend, sequence_length=sequence_length)
    label = f"{backend.value} @ seq={sequence_length}"
    print(f"\n[flash_attention] ── {label} ──")

    reset_memory(device)
    model = load_model_for_backend(source, backend, device, generative, dtype)

    if model is None:
        result.supported = False
        result.skip_reason = "Model failed to load with this attention backend."
        print(f"  ⚠ Skipped: {result.skip_reason}")
        return result

    inputs = prepare_inputs_at_length(tokenizer, raw_input, sequence_length, device)

    print(f"  Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        run_inference(model, inputs, device, generative, max_new_tokens)

    reset_memory(device)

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

def print_report(comparison: FlashAttentionComparison, sequence_lengths: list[int]):
    print("\n" + "=" * 85)
    print("  Flash Attention Strategy Report")
    print("=" * 85)

    for seq_len in sequence_lengths:
        print(f"\n  Sequence length: {seq_len} tokens")
        print(f"  {'Backend':<22} {'Latency (ms)':>14} {'Memory (MB)':>13} {'Throughput':>14} {'Speedup':>10}")
        print("  " + "-" * 75)

        eager = comparison.get(AttentionBackend.EAGER, seq_len)
        eager_latency = eager.mean_latency_ms if eager and eager.latencies_ms else 1.0

        for backend in AttentionBackend:
            r = comparison.get(backend, seq_len)
            if r is None:
                continue
            if not r.supported:
                print(f"  {backend.value:<22} {'—':>14} {'—':>13} {'—':>14} {'⚠ skip':>10}")
                continue
            speedup = eager_latency / r.mean_latency_ms if r.mean_latency_ms > 0 else 0
            print(
                f"  {backend.value:<22} {r.mean_latency_ms:>14.2f} "
                f"{r.peak_memory_mb:>13.1f} {r.throughput_tokens_per_sec:>13.2f} "
                f"{speedup:>9.2f}×"
            )

    print("\n" + "=" * 85)
    best_lat = comparison.best_for_latency()
    best_mem = comparison.best_for_memory()
    best_thr = comparison.best_for_throughput()

    print("  Recommendations:")
    if best_lat:
        print(f"  🚀 Best latency    → {best_lat.backend.value} @ seq={best_lat.sequence_length} ({best_lat.mean_latency_ms:.2f} ms)")
    if best_mem:
        print(f"  💾 Best memory     → {best_mem.backend.value} @ seq={best_mem.sequence_length} ({best_mem.peak_memory_mb:.1f} MB)")
    if best_thr:
        print(f"  ⚡ Best throughput  → {best_thr.backend.value} @ seq={best_thr.sequence_length} ({best_thr.throughput_tokens_per_sec:.2f} tok/s)")

    fa2_results = [r for r in comparison.supported_results() if r.backend == AttentionBackend.FLASH2]
    if fa2_results:
        avg_speedup = statistics.mean(
            comparison.get(AttentionBackend.EAGER, r.sequence_length).mean_latency_ms / r.mean_latency_ms
            for r in fa2_results
            if comparison.get(AttentionBackend.EAGER, r.sequence_length)
            and comparison.get(AttentionBackend.EAGER, r.sequence_length).latencies_ms
        )
        print(f"\n  📊 FlashAttention-2 average speedup over eager : {avg_speedup:.2f}×")

    print("=" * 85)


# ─── Full Strategy Runner (standalone / sweep) ────────────────────────────────

def run_flash_attention_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    backends: Optional[list[AttentionBackend]] = None,
    sequence_lengths: Optional[list[int]] = None,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> FlashAttentionComparison:
    """
    Full sweep across backends × sequence lengths.
    Used for standalone analysis or when the engine calls this directly.
    Returns a FlashAttentionComparison with Pareto-ready metrics.
    """
    default_model_path, default_input = _resolve_default_inputs()
    _model_path = model_path_override or default_model_path
    _input = input_override or default_input
    if not _model_path or not _input:
        raise ValueError(
            "Missing model/input. Pass model_path_override and input_override, "
            "or run standalone with: python flash_attention_strategy.py --m <model> --i <input>"
        )

    _backends  = backends       or list(AttentionBackend)
    _seq_lens  = sequence_lengths or SEQUENCE_LENGTHS

    device = resolve_device()
    source = str(Path(_model_path)) if Path(_model_path).exists() else _model_path
    config = AutoConfig.from_pretrained(source)
    generative = is_generative(config)
    dtype = torch.float16 if device.type in ("cuda", "xpu", "mps") else torch.float32

    print(f"[flash_attention] Model type : {config.model_type} ({'generative' if generative else 'encoder'})")
    print(f"[flash_attention] dtype      : {dtype}")

    sdpa_ok, sdpa_reason = check_sdpa_available()
    fa2_ok,  fa2_reason  = check_flash2_available(device)
    availability = {
        AttentionBackend.EAGER:  (True, ""),
        AttentionBackend.SDPA:   (sdpa_ok, sdpa_reason),
        AttentionBackend.FLASH2: (fa2_ok,  fa2_reason),
    }

    for backend, (ok, reason) in availability.items():
        status = "✅ available" if ok else f"⚠ unavailable — {reason}"
        print(f"  {backend.value:<22} : {status}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    comparison = FlashAttentionComparison()

    for seq_len in _seq_lens:
        for backend in _backends:
            ok, reason = availability[backend]
            if not ok:
                comparison.results.append(AttentionResult(
                    backend=backend, sequence_length=seq_len,
                    supported=False, skip_reason=reason,
                ))
                continue
            result = profile_one(
                source, backend, seq_len, device, tokenizer,
                _input, generative, dtype,
                warmup_runs, timed_runs, max_new_tokens,
            )
            comparison.results.append(result)

    print_report(comparison, _seq_lens)
    return comparison


# ─── Engine Adapter ───────────────────────────────────────────────────────────

def apply_flash_attention(
    model: torch.nn.Module,
    tokenizer,
) -> tuple[torch.nn.Module, any]:
    """
    Engine-facing adapter.  Signature: (model, tokenizer) → (model, tokenizer).

    Strategy:
      1. Inspect the device the model is already on.
      2. Walk BACKEND_PRIORITY (FLASH2 → SDPA → EAGER) and pick the first
         backend that is available on this device.
      3. Reload the model from its name_or_path with that attn_implementation.
         (A reload is necessary because attn_implementation is a load-time flag,
         not something that can be patched onto an already-instantiated model.)
      4. Return the reloaded model + the original tokenizer unchanged.

    The engine's profile_combos() already does a fresh load before calling
    apply_* functions, so the extra reload here is cheap — it just swaps the
    attention kernel inside the same checkpoint.
    """
    device = next(model.parameters()).device
    source = model.config.name_or_path  # set by from_pretrained automatically

    if not source:
        warnings.warn(
            "[apply_flash_attention] model.config.name_or_path is empty — "
            "cannot reload for attn_implementation swap. Returning model unchanged."
        )
        return model, tokenizer

    config     = model.config
    generative = is_generative(config)
    dtype      = next(model.parameters()).dtype

    # ── Pick best available backend ──────────────────────────────────────────
    sdpa_ok,  _ = check_sdpa_available()
    fa2_ok,   _ = check_flash2_available(device)

    availability = {
        AttentionBackend.EAGER:  True,
        AttentionBackend.SDPA:   sdpa_ok,
        AttentionBackend.FLASH2: fa2_ok,
    }

    chosen = AttentionBackend.EAGER
    for backend in BACKEND_PRIORITY:
        if availability[backend]:
            chosen = backend
            break

    print(f"[apply_flash_attention] Chose backend : {chosen.value} "
          f"(device={device.type}, dtype={dtype})")

    # ── Reload with chosen backend ───────────────────────────────────────────
    # Unload current model first to free VRAM before loading the new one
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    new_model = load_model_for_backend(
        source   = source,
        backend  = chosen,
        device   = device,
        generative = generative,
        dtype    = dtype,
    )

    if new_model is None:
        # load_model_for_backend already warned; fall back to EAGER
        warnings.warn(
            f"[apply_flash_attention] Reload with {chosen.value} failed. "
            "Falling back to EAGER."
        )
        new_model = load_model_for_backend(
            source=source, backend=AttentionBackend.EAGER,
            device=device, generative=generative, dtype=dtype,
        )

    return new_model, tokenizer


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path")
    parser.add_argument("--i", "-input",      dest="input_")
    args = parser.parse_args()
    run_flash_attention_strategy(
        model_path_override=args.model_path,
        input_override=args.input_,
    )
