"""
Shared runtime helpers for optimization strategies.
---------------------------------------------------
Every strategy used to copy-paste the same device/memory/inference plumbing.
This module is the single source of truth for that logic so strategies can stay
focused on *what* they change about the model, not on benchmarking mechanics.

Public surface:
    Device      : resolve_device, sync, reset_memory, peak_memory_mb, pick_dtype
    Model       : is_generative, ensure_pad_token, model_size_mb, DECODER_ONLY_TYPES
    Inference   : read_prompt, tokenize, run_inference
    Stats       : LatencyStats, summarize_latencies
    Constants   : WARMUP_RUNS, TIMED_RUNS, MAX_NEW_TOKENS
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Optional

import torch


# ─── Default benchmark knobs ──────────────────────────────────────────────────
WARMUP_RUNS = 3
TIMED_RUNS = 10
MAX_NEW_TOKENS = 50


# ─── Architecture detection ───────────────────────────────────────────────────
# Decoder-only / autoregressive families. Used to decide whether generate() and
# KV-cache style optimizations are meaningful for a given checkpoint.
DECODER_ONLY_TYPES = {
    "gpt2", "gpt_neo", "gpt_neox", "gptj", "bloom", "llama",
    "mistral", "mixtral", "falcon", "opt", "phi", "phi3", "gemma", "gemma2",
    "qwen2", "qwen2_moe", "stablelm", "mpt", "starcoder2", "cohere",
}


def is_generative(config) -> bool:
    """True if the model is a decoder-only (autoregressive) transformer."""
    model_type = getattr(config, "model_type", "").lower()
    return any(d in model_type for d in DECODER_ONLY_TYPES)


# ─── Device setup ─────────────────────────────────────────────────────────────
def resolve_device(verbose: bool = True) -> torch.device:
    """Pick the best available accelerator: CUDA → XPU → MPS → CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            props = torch.cuda.get_device_properties(0)
            print(f"[device] NVIDIA GPU : {props.name} ({props.total_memory / 1e9:.1f} GB)")
            print(f"         Compute    : {props.major}.{props.minor}")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu")
        if verbose:
            print("[device] Intel XPU detected.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        if verbose:
            print("[device] Apple MPS detected.")
    else:
        device = torch.device("cpu")
        if verbose:
            print("[device] No GPU — running on CPU.")
    return device


def pick_dtype(device: torch.device) -> torch.dtype:
    """Half precision on accelerators, full precision on CPU."""
    if device.type in ("cuda", "xpu", "mps"):
        return torch.float16
    return torch.float32


def sync(device: torch.device) -> None:
    """Block until queued device work finishes — required for honest timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_memory(device: torch.device) -> None:
    """Free caches and reset peak-memory counters between measurements."""
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()


def peak_memory_mb(device: torch.device) -> float:
    """Peak allocator memory in MB for the device (0.0 on CPU — untracked)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


# ─── Model / tokenizer helpers ────────────────────────────────────────────────
def ensure_pad_token(tokenizer) -> None:
    """Causal LMs (e.g. GPT-2) ship without a pad token — fall back to eos."""
    if tokenizer is not None and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def model_size_mb(model: torch.nn.Module) -> float:
    """Parameter footprint in MB (numel × element size)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


def resolve_source(model_path: str) -> str:
    """Normalize a model id: local path if it exists, else a Hub id string."""
    p = Path(model_path)
    return str(p) if p.exists() else model_path


# ─── Input preparation ────────────────────────────────────────────────────────
def read_prompt(raw_input: str) -> str:
    """Return literal text, or the contents of a file if raw_input is a path."""
    try:
        if Path(raw_input).is_file():
            return Path(raw_input).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        pass
    return raw_input


def tokenize(
    tokenizer,
    raw_input: str,
    device: torch.device,
    *,
    max_length: Optional[int] = None,
    pad_to_max: bool = False,
) -> dict:
    """
    Tokenize a prompt (or file) and move tensors to `device`.

    pad_to_max + max_length together produce fixed-length inputs, used by the
    flash-attention sweep to compare backends at controlled sequence lengths.
    """
    prompt = read_prompt(raw_input)
    kwargs: dict = {"return_tensors": "pt"}
    if max_length is not None:
        kwargs["max_length"] = max_length
        kwargs["truncation"] = True
        kwargs["padding"] = "max_length" if pad_to_max else True
    tokens = tokenizer(prompt, **kwargs)
    return {k: v.to(device) for k, v in tokens.items()}


# ─── Inference runner ─────────────────────────────────────────────────────────
def run_inference(
    model: torch.nn.Module,
    inputs: dict,
    device: torch.device,
    *,
    generative: bool,
    max_new_tokens: int = MAX_NEW_TOKENS,
    use_cache: bool = True,
) -> tuple[float, int]:
    """
    Run one inference pass and return (latency_ms, tokens_produced).

    Generative models call generate(); encoders call a single forward pass.
    Timing brackets device synchronization so accelerator latency is captured.
    """
    sync(device)
    t0 = time.perf_counter()

    with torch.no_grad():
        if generative:
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                do_sample=False,
                pad_token_id=getattr(model.config, "eos_token_id", None),
            )
            tokens_out = output.shape[-1] - inputs["input_ids"].shape[-1]
        else:
            model(**inputs)
            tokens_out = inputs["input_ids"].shape[-1]

    sync(device)
    return (time.perf_counter() - t0) * 1000.0, tokens_out


# ─── Latency statistics ───────────────────────────────────────────────────────
class LatencyStats:
    """Computed view over a list of latency samples (ms). Stateless wrapper."""

    def __init__(self, latencies_ms: list[float], tokens_generated: int = 0):
        self.latencies_ms = latencies_ms
        self.tokens_generated = tokens_generated

    @property
    def mean(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def median(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def stdev(self) -> float:
        return statistics.stdev(self.latencies_ms) if len(self.latencies_ms) > 1 else 0.0

    @property
    def throughput_tps(self) -> float:
        if self.mean == 0 or self.tokens_generated == 0:
            return 0.0
        return self.tokens_generated / (self.mean / 1000)

    def as_dict(self) -> dict:
        lat = self.latencies_ms
        return {
            "mean_latency_ms": round(self.mean, 3),
            "median_latency_ms": round(self.median, 3),
            "stdev_ms": round(self.stdev, 3),
            "min_latency_ms": round(min(lat), 3) if lat else 0.0,
            "max_latency_ms": round(max(lat), 3) if lat else 0.0,
            "throughput_tokens_per_sec": round(self.throughput_tps, 2),
        }


def summarize_latencies(latencies_ms: list[float], tokens_generated: int = 0) -> LatencyStats:
    return LatencyStats(latencies_ms, tokens_generated)
