"""
CUDA/CPU Model Profiler — Intelligence Edition
-----------------------------------------------
Transforms raw profiler telemetry into:
  • bottleneck diagnosis
  • optimization recommendations
  • efficiency scoring
  • human-readable performance narratives
  • structured JSON for browser dashboards

Usage:
    python profiler.py --model <hub_id_or_path> --input "<text>"
"""

import json
import argparse
import math
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
WARMUP_RUNS   = 5
TIMED_RUNS    = 20
TOP_OPERATORS = 25

PROJECT_ROOT        = Path(__file__).resolve().parents[1]
PROFILE_OUTPUT_DIR  = PROJECT_ROOT / "web" / "data" / "profiles"
LATEST_PROFILE_JSON = PROFILE_OUTPUT_DIR / "latest_profile.json"
HISTORY_DIR         = PROFILE_OUTPUT_DIR / "history"
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_source, **kwargs):
    """
    Load a model + tokenizer from a Hub ID, local path, weight dict, or
    a pre-instantiated nn.Module.
    """
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if isinstance(model_source, dict):
        config_path  = model_source.get("config", model_source.get("path"))
        weights_path = model_source.get("weights")
        config       = AutoConfig.from_pretrained(config_path)
        model        = AutoModel.from_config(config)
        if weights_path and os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state_dict)
        tokenizer = AutoTokenizer.from_pretrained(config_path)

    elif isinstance(model_source, str):
        model     = AutoModel.from_pretrained(model_source, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_source, **kwargs)

    elif isinstance(model_source, torch.nn.Module):
        model     = model_source
        tokenizer = kwargs.get("tokenizer", None)

    else:
        raise TypeError(f"Unsupported model_source type: {type(model_source)}")

    model = model.to(DEVICE).eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess(text: str, tokenizer, max_length=512, return_tensors="pt") -> dict:
    # GPT-2 and other causal LMs have no pad token by default — use eos instead
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokens = tokenizer(
        text,
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors=return_tensors,
    )
    return {k: v.to(DEVICE) for k, v in tokens.items()}


# ---------------------------------------------------------------------------
# Timed inference
# ---------------------------------------------------------------------------
def timed_inference(model: torch.nn.Module, inputs: dict) -> float:
    """Run one forward pass and return wall-clock time in milliseconds."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        _ = model(**inputs)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


# ---------------------------------------------------------------------------
# Profiler trace
# ---------------------------------------------------------------------------
def run_profiler(model: torch.nn.Module, inputs: dict):
    activities = [ProfilerActivity.CPU]
    if DEVICE == "cuda":
        activities.append(ProfilerActivity.CUDA)

    # Warmup
    for _ in range(WARMUP_RUNS):
        timed_inference(model, inputs)

    print("[profile] Capturing torch profiler trace …")
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        with record_function("model_inference"):
            with torch.no_grad():
                _ = model(**inputs)
    return prof


# ---------------------------------------------------------------------------
# Operator parsing
# ---------------------------------------------------------------------------
_ATTENTION_KEYWORDS    = ("attention", "softmax", "scaled_dot", "attn")
_MATMUL_KEYWORDS       = ("mm", "matmul", "gemm", "linear", "addmm", "bmm")
_NORM_KEYWORDS         = ("layer_norm", "group_norm", "batch_norm", "norm")
_ACTIVATION_KEYWORDS   = ("gelu", "relu", "silu", "sigmoid", "tanh", "activation")
_EMBEDDING_KEYWORDS    = ("embedding",)
_MOVEMENT_KEYWORDS     = ("copy", "contiguous", "permute", "transpose",
                          "reshape", "view", "cat", "stack", "to")
_MEMORY_KEYWORDS       = ("alloc", "free", "malloc", "reserve", "empty")


def _categorise_operator(name: str) -> str:
    n = name.lower()
    if any(k in n for k in _ATTENTION_KEYWORDS):  return "attention"
    if any(k in n for k in _MATMUL_KEYWORDS):     return "matmul_gemm"
    if any(k in n for k in _NORM_KEYWORDS):        return "normalization"
    if any(k in n for k in _ACTIVATION_KEYWORDS):  return "activation"
    if any(k in n for k in _EMBEDDING_KEYWORDS):   return "embedding"
    if any(k in n for k in _MOVEMENT_KEYWORDS):    return "tensor_movement"
    if any(k in n for k in _MEMORY_KEYWORDS):      return "memory_ops"
    return "miscellaneous"


def parse_operators(prof) -> list[dict]:
    ops = []
    for evt in prof.key_averages():
        ops.append({
            "name":                    evt.key,
            "category":                _categorise_operator(evt.key),
            "calls":                   int(evt.count),
            "cpu_time_total_ms":       round(evt.cpu_time_total        / 1e3, 4),
            "self_cpu_time_total_ms":  round(evt.self_cpu_time_total   / 1e3, 4),
            "cuda_time_total_ms":      round(getattr(evt, "cuda_time_total",      0.0) / 1e3, 4),
            "self_cuda_time_total_ms": round(getattr(evt, "self_cuda_time_total", 0.0) / 1e3, 4),
            "cpu_memory_self_bytes":   int(getattr(evt, "self_cpu_memory_usage",  0)),
            "cuda_memory_self_bytes":  int(getattr(evt, "self_cuda_memory_usage", 0)),
            "flops":                   int(getattr(evt, "flops", 0) or 0),
        })

    sort_key = "cuda_time_total_ms" if DEVICE == "cuda" else "cpu_time_total_ms"
    ops.sort(key=lambda o: o.get(sort_key, 0.0), reverse=True)
    return ops[:TOP_OPERATORS]


# ---------------------------------------------------------------------------
# Category rollup
# ---------------------------------------------------------------------------
def _category_breakdown(operators: list[dict]) -> dict:
    totals: dict[str, float] = {}
    sort_key = "cuda_time_total_ms" if DEVICE == "cuda" else "cpu_time_total_ms"
    grand_total = sum(o[sort_key] for o in operators) or 1.0
    for op in operators:
        cat = op["category"]
        totals[cat] = totals.get(cat, 0.0) + op[sort_key]

    breakdown = {}
    for cat, t in sorted(totals.items(), key=lambda x: x[1], reverse=True):
        breakdown[cat] = {
            "total_ms":   round(t, 4),
            "percentage": round(t / grand_total * 100, 2),
        }
    return breakdown


# ---------------------------------------------------------------------------
# Latency statistics
# ---------------------------------------------------------------------------
def _latency_stats(latencies: list[float]) -> dict:
    s = sorted(latencies)
    n = len(s)

    def pct(p):
        idx = min(int(math.ceil(p / 100 * n)) - 1, n - 1)
        return round(s[max(idx, 0)], 4)

    mean   = statistics.mean(latencies)
    median = statistics.median(latencies)
    stdev  = statistics.stdev(latencies) if n > 1 else 0.0
    cv     = (stdev / mean * 100) if mean else 0.0          # coefficient of variation

    # Histogram (8 equal-width buckets)
    lo, hi  = s[0], s[-1]
    span    = hi - lo or 1.0
    buckets = 8
    hist    = [0] * buckets
    for v in s:
        b = min(int((v - lo) / span * buckets), buckets - 1)
        hist[b] += 1

    # Consistency score  (100 = perfectly stable, 0 = wild)
    stability = max(0.0, 100.0 - cv * 5)

    return {
        "mean_ms":       round(mean, 4),
        "median_ms":     round(median, 4),
        "std_ms":        round(stdev, 4),
        "min_ms":        round(s[0], 4),
        "max_ms":        round(s[-1], 4),
        "p50_ms":        pct(50),
        "p90_ms":        pct(90),
        "p95_ms":        pct(95),
        "p99_ms":        pct(99),
        "cv_pct":        round(cv, 2),
        "stability_score": round(stability, 1),
        "histogram":     {"buckets": hist, "lo_ms": round(lo, 4), "hi_ms": round(hi, 4)},
        "raw_ms":        [round(v, 4) for v in latencies],
    }


# ---------------------------------------------------------------------------
# GPU efficiency
# ---------------------------------------------------------------------------
def _gpu_efficiency(operators: list[dict], latency: dict) -> dict:
    if DEVICE != "cuda":
        return {"available": False, "reason": "No CUDA device detected."}

    total_cuda_ms = sum(o["cuda_time_total_ms"] for o in operators)
    total_cpu_ms  = sum(o["cpu_time_total_ms"]  for o in operators)
    wall_ms       = latency["mean_ms"] or 1.0

    gpu_active_pct  = min(round(total_cuda_ms / wall_ms * 100, 1), 100.0)
    cpu_wait_pct    = max(round((wall_ms - total_cuda_ms) / wall_ms * 100, 1), 0.0)
    gpu_idle_pct    = max(round(100.0 - gpu_active_pct, 1), 0.0)

    # Heuristic: compute-bound if CUDA >> CPU; memory-bound proxy
    ratio = total_cuda_ms / (total_cpu_ms or 1.0)
    compute_bound_estimate = min(round(ratio / (ratio + 1) * 100, 1), 100.0)
    memory_bound_estimate  = round(100.0 - compute_bound_estimate, 1)

    # Tensor-core proxy: fraction of matmul/GEMM time
    matmul_ms = sum(
        o["cuda_time_total_ms"] for o in operators
        if o["category"] == "matmul_gemm"
    )
    tensor_core_estimate = round(matmul_ms / (total_cuda_ms or 1.0) * 100, 1)

    score = round(gpu_active_pct * 0.6 + tensor_core_estimate * 0.4, 1)

    narrative = (
        "GPU is being fed efficiently by the CPU."
        if gpu_idle_pct < 15
        else "GPU is sitting idle for a notable fraction of inference — the CPU may be a bottleneck."
    )

    return {
        "available":              True,
        "gpu_active_pct":         gpu_active_pct,
        "gpu_idle_pct":           gpu_idle_pct,
        "cpu_wait_pct":           cpu_wait_pct,
        "compute_bound_estimate": compute_bound_estimate,
        "memory_bound_estimate":  memory_bound_estimate,
        "tensor_core_estimate":   tensor_core_estimate,
        "efficiency_score":       score,
        "narrative":              narrative,
    }


# ---------------------------------------------------------------------------
# Memory health
# ---------------------------------------------------------------------------
def _memory_health(operators: list[dict]) -> dict:
    total_cuda_alloc = sum(max(o["cuda_memory_self_bytes"], 0) for o in operators)
    total_cpu_alloc  = sum(max(o["cpu_memory_self_bytes"],  0) for o in operators)

    # Peak VRAM from PyTorch allocator
    if DEVICE == "cuda":
        peak_vram_bytes    = torch.cuda.max_memory_allocated()
        reserved_bytes     = torch.cuda.memory_reserved()
        fragmentation_pct  = round(
            max(0, reserved_bytes - peak_vram_bytes) / (reserved_bytes or 1) * 100, 1
        )
    else:
        peak_vram_bytes   = 0
        reserved_bytes    = 0
        fragmentation_pct = 0.0

    # Allocation churn proxy: ops with many calls * small allocations
    churn_ops = [o for o in operators if o["calls"] > 50 and o["category"] == "memory_ops"]
    churn_risk = "High" if len(churn_ops) > 3 else ("Medium" if len(churn_ops) > 0 else "Low")

    score = max(0.0, 100.0 - fragmentation_pct - (10 if churn_risk == "High" else 0))

    return {
        "peak_vram_bytes":     peak_vram_bytes,
        "peak_vram_mb":        round(peak_vram_bytes / 1e6, 2),
        "reserved_vram_bytes": reserved_bytes,
        "reserved_vram_mb":    round(reserved_bytes / 1e6, 2),
        "fragmentation_pct":   fragmentation_pct,
        "allocation_churn":    churn_risk,
        "total_cuda_alloc_mb": round(total_cuda_alloc / 1e6, 4),
        "total_cpu_alloc_mb":  round(total_cpu_alloc  / 1e6, 4),
        "memory_score":        round(score, 1),
    }


# ---------------------------------------------------------------------------
# Transformer detection
# ---------------------------------------------------------------------------
def _transformer_analysis(operators: list[dict], category_breakdown: dict) -> dict:
    attn_pct   = category_breakdown.get("attention",  {}).get("percentage", 0.0)
    matmul_pct = category_breakdown.get("matmul_gemm", {}).get("percentage", 0.0)
    move_pct   = category_breakdown.get("tensor_movement", {}).get("percentage", 0.0)

    is_transformer = attn_pct > 5 or matmul_pct > 20

    if not is_transformer:
        return {"detected": False}

    kv_pressure    = attn_pct > 30
    reshape_heavy  = move_pct > 15
    attention_dominant = attn_pct > 40

    signals = []
    if attention_dominant:
        signals.append("Attention operations dominate runtime — FlashAttention or sliding-window attention may help.")
    if kv_pressure:
        signals.append("KV cache pressure suspected — consider paged attention or reduced sequence length.")
    if reshape_heavy:
        signals.append("Excessive tensor reshaping/transposition detected — operator fusion could reduce overhead.")

    return {
        "detected":           True,
        "attention_pct":      attn_pct,
        "matmul_pct":         matmul_pct,
        "attention_dominant": attention_dominant,
        "kv_cache_pressure":  kv_pressure,
        "reshape_overhead":   reshape_heavy,
        "signals":            signals,
    }


# ---------------------------------------------------------------------------
# Diagnosis engine
# ---------------------------------------------------------------------------
def _diagnose(latency: dict, gpu: dict, memory: dict,
               categories: dict, transformer: dict) -> list[dict]:
    """
    Rule-based bottleneck diagnosis.
    Returns a ranked list of bottlenecks with severity + suggestions.
    """
    bottlenecks = []

    def add(title, explanation, severity, suggestions, impact):
        bottlenecks.append({
            "title":       title,
            "explanation": explanation,
            "severity":    severity,   # critical / warning / info
            "impact":      impact,     # 0-100 estimated performance impact
            "suggestions": suggestions,
        })

    # --- GPU starvation ---
    if gpu.get("available") and gpu.get("gpu_idle_pct", 0) > 20:
        add(
            "GPU Starvation",
            "The GPU is idle for a significant portion of inference. "
            "The CPU cannot feed the GPU fast enough, causing compute units to wait.",
            severity="critical" if gpu["gpu_idle_pct"] > 40 else "warning",
            impact=min(int(gpu["gpu_idle_pct"]), 80),
            suggestions=[
                {"action": "Increase batch size", "complexity": "low",
                 "benefit": "Keeps GPU fed with more work per dispatch."},
                {"action": "Increase DataLoader workers", "complexity": "low",
                 "benefit": "Reduces CPU-side preprocessing bottleneck."},
                {"action": "Enable CUDA Graphs", "complexity": "medium",
                 "benefit": "Eliminates kernel launch overhead for static graphs."},
            ],
        )

    # --- Attention bottleneck ---
    attn_pct = categories.get("attention", {}).get("percentage", 0)
    if attn_pct > 35:
        add(
            "Attention Bottleneck",
            f"Attention operations consume {attn_pct:.1f}% of total runtime. "
            "As sequence length grows this will scale quadratically.",
            severity="critical" if attn_pct > 50 else "warning",
            impact=int(attn_pct * 0.7),
            suggestions=[
                {"action": "Enable FlashAttention (flash_attn)", "complexity": "medium",
                 "benefit": "Reduces attention memory and compute by up to 4×."},
                {"action": "Reduce sequence length", "complexity": "low",
                 "benefit": "Directly reduces quadratic attention cost."},
                {"action": "Use sliding-window or sparse attention", "complexity": "high",
                 "benefit": "Sub-quadratic attention for long sequences."},
            ],
        )

    # --- Latency instability ---
    if latency["cv_pct"] > 15:
        add(
            "Latency Instability",
            f"Inference latency varies by {latency['cv_pct']:.1f}% (coefficient of variation). "
            "P99 latency is {:.1f}× the median — users will experience inconsistent response times.".format(
                latency["p99_ms"] / (latency["median_ms"] or 1)
            ),
            severity="warning",
            impact=30,
            suggestions=[
                {"action": "Enable CUDA Graphs", "complexity": "medium",
                 "benefit": "Removes launch overhead jitter for static workloads."},
                {"action": "Warm up model before serving", "complexity": "low",
                 "benefit": "Eliminates cold-start latency spikes."},
                {"action": "Pin memory for DataLoader", "complexity": "low",
                 "benefit": "Reduces PCIe transfer variance."},
            ],
        )

    # --- Memory fragmentation ---
    if memory.get("fragmentation_pct", 0) > 20:
        add(
            "Memory Fragmentation",
            f"~{memory['fragmentation_pct']:.0f}% of reserved VRAM appears fragmented. "
            "Usable VRAM may be lower than reported allocation.",
            severity="warning",
            impact=20,
            suggestions=[
                {"action": "Use torch.cuda.empty_cache() between runs", "complexity": "low",
                 "benefit": "Releases cached allocations back to the OS."},
                {"action": "Enable quantization (int8/fp16)", "complexity": "medium",
                 "benefit": "Reduces peak VRAM footprint significantly."},
                {"action": "Use paged attention (vLLM)", "complexity": "high",
                 "benefit": "Eliminates KV cache fragmentation for LLM serving."},
            ],
        )

    # --- Memory-bound execution ---
    if gpu.get("available") and gpu.get("memory_bound_estimate", 0) > 65:
        add(
            "Memory Bandwidth Limited",
            "Inference is bottlenecked by memory bandwidth rather than raw compute. "
            "GPU arithmetic units spend more time waiting for data than computing.",
            severity="warning",
            impact=40,
            suggestions=[
                {"action": "Use mixed precision (bf16/fp16)", "complexity": "low",
                 "benefit": "Halves memory bandwidth requirements."},
                {"action": "Fuse operators with torch.compile()", "complexity": "medium",
                 "benefit": "Reduces round-trips to VRAM by merging kernel passes."},
                {"action": "Enable quantization (int8)", "complexity": "medium",
                 "benefit": "Reduces model weight bandwidth by 4×."},
            ],
        )

    # --- Excessive tensor movement ---
    move_pct = categories.get("tensor_movement", {}).get("percentage", 0)
    if move_pct > 20:
        add(
            "Excessive Tensor Reshaping",
            f"Tensor movement and reshaping operations account for {move_pct:.1f}% of runtime. "
            "These are often zero-compute but add overhead and hurt cache efficiency.",
            severity="info",
            impact=15,
            suggestions=[
                {"action": "Fuse reshape/permute with adjacent kernels", "complexity": "high",
                 "benefit": "Eliminates unnecessary memory reads/writes."},
                {"action": "Use contiguous() before large ops", "complexity": "low",
                 "benefit": "Ensures optimal memory layout for CUDA kernels."},
            ],
        )

    # --- Low matmul utilization ---
    matmul_pct = categories.get("matmul_gemm", {}).get("percentage", 0)
    if DEVICE == "cuda" and matmul_pct < 30:
        add(
            "Underutilized Tensor Cores",
            "Matrix multiplication (GEMM) accounts for less than 30% of GPU time. "
            "Tensor cores are underutilized — a significant fraction of GPU compute remains idle.",
            severity="info",
            impact=25,
            suggestions=[
                {"action": "Use torch.compile() with reduce-overhead mode", "complexity": "medium",
                 "benefit": "Fuses small kernels to expose larger GEMM opportunities."},
                {"action": "Increase batch size", "complexity": "low",
                 "benefit": "Larger batches improve GEMM efficiency."},
                {"action": "Use mixed precision (bf16)", "complexity": "low",
                 "benefit": "Activates tensor core paths for fp16/bf16 GEMM."},
            ],
        )

    bottlenecks.sort(key=lambda b: b["impact"], reverse=True)
    return bottlenecks


# ---------------------------------------------------------------------------
# Health scoring
# ---------------------------------------------------------------------------
def _score_label(score: float) -> str:
    if score >= 80: return "Excellent"
    if score >= 60: return "Good"
    if score >= 40: return "Warning"
    return "Critical"


def _health_scores(latency: dict, gpu: dict, memory: dict,
                   throughput_sps: float) -> dict:
    # Latency stability score (0-100)
    latency_score = latency["stability_score"]

    # GPU efficiency score
    gpu_score = gpu.get("efficiency_score", 50.0) if gpu.get("available") else 50.0

    # Memory score
    mem_score = memory.get("memory_score", 75.0)

    # Throughput score (normalised against 100 samples/sec heuristic)
    tput_score = min(round(throughput_sps / 100 * 100, 1), 100.0)

    # Overall weighted average
    overall = round(
        latency_score * 0.30 +
        gpu_score     * 0.30 +
        mem_score     * 0.20 +
        tput_score    * 0.20,
        1,
    )

    def entry(name, score, detail=""):
        return {
            "score":       round(score, 1),
            "label":       _score_label(score),
            "detail":      detail,
        }

    return {
        "overall":    entry("Overall Inference Health", overall),
        "latency":    entry("Latency Stability",   latency_score,
                            f"CV={latency['cv_pct']:.1f}%"),
        "gpu":        entry("GPU Efficiency",       gpu_score),
        "memory":     entry("Memory Health",        mem_score,
                            f"Fragmentation={memory.get('fragmentation_pct', 0):.0f}%"),
        "throughput": entry("Throughput Efficiency", tput_score,
                            f"{round(throughput_sps, 2)} samples/sec"),
    }


# ---------------------------------------------------------------------------
# Optimization opportunities
# ---------------------------------------------------------------------------
def _optimization_opportunities(bottlenecks: list[dict],
                                 transformer: dict, latency: dict) -> list[dict]:
    opps = []

    for b in bottlenecks:
        for s in b.get("suggestions", []):
            opps.append({
                "action":      s["action"],
                "benefit":     s["benefit"],
                "complexity":  s["complexity"],
                "priority":    b["severity"],
                "source":      b["title"],
            })

    # Global quick wins
    if DEVICE == "cuda":
        opps.append({
            "action":     "Enable torch.compile(mode='reduce-overhead')",
            "benefit":    "Reduces kernel launch overhead by 20-40% on static shapes.",
            "complexity": "low",
            "priority":   "info",
            "source":     "General Best Practice",
        })
        opps.append({
            "action":     "Use bf16 automatic mixed precision (torch.autocast)",
            "benefit":    "Roughly halves memory bandwidth and may improve throughput by 1.5-2×.",
            "complexity": "low",
            "priority":   "info",
            "source":     "General Best Practice",
        })

    if transformer.get("detected"):
        opps.append({
            "action":     "Profile with varying sequence lengths to detect quadratic scaling",
            "benefit":    "Identifies whether attention is the primary scaling bottleneck.",
            "complexity": "low",
            "priority":   "info",
            "source":     "Transformer Analysis",
        })

    # Deduplicate by action
    seen = set()
    unique = []
    for o in opps:
        if o["action"] not in seen:
            seen.add(o["action"])
            unique.append(o)

    return unique


# ---------------------------------------------------------------------------
# Executive summary
# ---------------------------------------------------------------------------
def _executive_summary(scores: dict, bottlenecks: list[dict],
                        latency: dict, gpu: dict) -> dict:
    overall = scores["overall"]["score"]
    label   = scores["overall"]["label"]
    top     = bottlenecks[0]["title"] if bottlenecks else "None detected"

    if overall >= 80:
        narrative = (
            "Inference is running efficiently. "
            "No critical bottlenecks were detected."
        )
    elif overall >= 60:
        narrative = (
            f"Inference is functional but suboptimal. "
            f"Primary concern: {top}. "
            "Targeted optimizations could meaningfully improve performance."
        )
    else:
        narrative = (
            f"Inference has significant performance problems. "
            f"The most critical bottleneck is: {top}. "
            "Immediate optimization is recommended before production deployment."
        )

    if DEVICE == "cuda":
        device_note = (
            f"GPU utilization: {gpu.get('gpu_active_pct', 0):.0f}% active, "
            f"{gpu.get('gpu_idle_pct', 0):.0f}% idle."
        )
    else:
        device_note = "Running on CPU — consider GPU deployment for production workloads."

    return {
        "health_label":          label,
        "overall_score":         overall,
        "primary_bottleneck":    top,
        "bottleneck_count":      len(bottlenecks),
        "narrative":             narrative,
        "device_note":           device_note,
        "latency_summary":       (
            f"Mean {latency['mean_ms']:.1f} ms | "
            f"P95 {latency['p95_ms']:.1f} ms | "
            f"Stability: {latency['stability_score']:.0f}/100"
        ),
    }


# ---------------------------------------------------------------------------
# Build full payload
# ---------------------------------------------------------------------------
def build_payload(latencies: list[float], prof,
                  model_path_arg: str, input_arg: str,
                  strategy_combo: list[str] | None = None,
                  optimization_run_id: str | None = None) -> dict:

    operators  = parse_operators(prof)
    categories = _category_breakdown(operators)
    latency    = _latency_stats(latencies)
    gpu        = _gpu_efficiency(operators, latency)
    memory     = _memory_health(operators)
    transformer = _transformer_analysis(operators, categories)
    bottlenecks = _diagnose(latency, gpu, memory, categories, transformer)
    throughput  = round(1000.0 / latency["mean_ms"], 4) if latency["mean_ms"] else 0.0
    scores      = _health_scores(latency, gpu, memory, throughput)
    opportunities = _optimization_opportunities(bottlenecks, transformer, latency)
    summary     = _executive_summary(scores, bottlenecks, latency, gpu)

    return {
        "meta": {
            "timestamp_utc":   datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "device":          DEVICE,
            "device_name":     torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
            "model_path_arg":  model_path_arg,
            "input_path_arg":  input_arg,
            "profile_type":    "optimization" if strategy_combo is not None else "profile",
            "strategy_combo":  strategy_combo if strategy_combo is not None else ["baseline"],
            "optimization_run_id": optimization_run_id,
            "warmup_runs":     WARMUP_RUNS,
            "timed_runs":      TIMED_RUNS,
            "profiler_version": "intelligence-1.0",
        },
        "executive_summary":         summary,
        "health_scores":             scores,
        "latency":                   latency,
        "throughput": {
            "samples_per_sec":       throughput,
            "ms_per_sample":         round(latency["mean_ms"], 4),
        },
        "objectives": {
            "throughput": throughput,
            "p95_latency_ms": latency["p95_ms"],
            "peak_memory_mb": memory["peak_vram_mb"] if DEVICE == "cuda" else memory["total_cpu_alloc_mb"],
            "overall_health": scores["overall"]["score"],
        },
        "gpu_efficiency":            gpu,
        "memory_health":             memory,
        "bottlenecks":               bottlenecks,
        "optimization_opportunities": opportunities,
        "operator_analysis": {
            "top_operators":         operators,
            "category_breakdown":    categories,
            "dominant_category":     max(categories, key=lambda k: categories[k]["percentage"])
                                     if categories else "unknown",
        },
        "transformer_analysis":      transformer,
        # Raw profiler output kept under advanced_diagnostics
        "advanced_diagnostics": {
            "raw_latencies_ms": latency["raw_ms"],
            "operator_table_text": None,   # populated in write step if needed
        },
    }


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------
def write_profile_json(payload: dict, filename_prefix: str = "profile",
                       update_latest: bool = True):
    PROFILE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    timestamp    = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    history_file = HISTORY_DIR / f"{filename_prefix}_{timestamp}.json"

    paths = [history_file]
    if update_latest:
        paths.append(LATEST_PROFILE_JSON)
    for path in paths:
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(f"[output] Latest  : {LATEST_PROFILE_JSON}")
    print(f"[output] Archive : {history_file}")


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------
_SEV_ICON = {"critical": "✖ CRITICAL", "warning": "⚠ WARNING", "info": "● INFO"}
_SCORE_BAR_WIDTH = 20


def _bar(score: float) -> str:
    filled = int(score / 100 * _SCORE_BAR_WIDTH)
    return "█" * filled + "░" * (_SCORE_BAR_WIDTH - filled)


def print_terminal_report(payload: dict):
    s   = payload["executive_summary"]
    sc  = payload["health_scores"]
    lat = payload["latency"]
    mem = payload["memory_health"]
    gpu = payload["gpu_efficiency"]
    ops = payload["operator_analysis"]
    bn  = payload["bottlenecks"]
    opp = payload["optimization_opportunities"]
    tpu = payload["throughput"]

    W = 72
    div = "─" * W

    def hdr(title):
        print(f"\n{'━' * W}")
        print(f"  {title}")
        print(f"{'━' * W}")

    def row(label, value, width=30):
        print(f"  {label:<{width}} {value}")

    # ── Executive Summary ───────────────────────────────────────────────────
    print("\n" + "═" * W)
    print("  ◈  INFERENCE INTELLIGENCE REPORT")
    print("═" * W)
    print(f"  Model     : {payload['meta'].get('model_path_arg', '—')}")
    print(f"  Device    : {payload['meta']['device_name']} ({payload['meta']['device'].upper()})")
    print(f"  Timestamp : {payload['meta']['timestamp_utc']}")
    print(div)
    print(f"  Overall Health :  {sc['overall']['score']:.0f}/100  [{_bar(sc['overall']['score'])}]  {sc['overall']['label'].upper()}")
    print(f"\n  {s['narrative']}")
    print(f"\n  {s['device_note']}")
    print(f"  Latency   : {s['latency_summary']}")

    # ── Health Scores ───────────────────────────────────────────────────────
    hdr("HEALTH SCORES")
    for key, entry in sc.items():
        detail = f"  ({entry['detail']})" if entry.get("detail") else ""
        print(f"  {key.title():<18} {entry['score']:5.1f}/100  {_bar(entry['score'])}  {entry['label']}{detail}")

    # ── Top Bottlenecks ─────────────────────────────────────────────────────
    hdr("TOP BOTTLENECKS  (ranked by performance impact)")
    if bn:
        for i, b in enumerate(bn, 1):
            icon = _SEV_ICON.get(b["severity"], "●")
            print(f"\n  {i}. [{icon}]  {b['title']}  (impact ≈{b['impact']}%)")
            print(f"     {b['explanation']}")
    else:
        print("  No significant bottlenecks detected.")

    # ── Optimization Opportunities ──────────────────────────────────────────
    hdr("OPTIMIZATION OPPORTUNITIES")
    priority_order = {"critical": 0, "warning": 1, "info": 2}
    opp_sorted = sorted(opp, key=lambda o: priority_order.get(o["priority"], 9))
    for o in opp_sorted[:8]:
        icon = {"critical": "★★★", "warning": "★★ ", "info": "★  "}.get(o["priority"], "   ")
        print(f"  {icon} {o['action']}")
        print(f"      → {o['benefit']}")
        print(f"        Complexity: {o['complexity']:<8}  Source: {o['source']}")
        print()

    # ── Latency Distribution ────────────────────────────────────────────────
    hdr("LATENCY DISTRIBUTION")
    row("Mean",   f"{lat['mean_ms']:.3f} ms")
    row("Median", f"{lat['median_ms']:.3f} ms")
    row("P90",    f"{lat['p90_ms']:.3f} ms")
    row("P95",    f"{lat['p95_ms']:.3f} ms")
    row("P99",    f"{lat['p99_ms']:.3f} ms")
    row("Std Dev", f"{lat['std_ms']:.3f} ms")
    row("Stability Score", f"{lat['stability_score']:.1f}/100  — "
        + ("Consistent ✓" if lat['stability_score'] > 70 else "Unstable ⚠"))
    row("Throughput", f"{tpu['samples_per_sec']:.2f} samples/sec")

    # ── Memory Health ───────────────────────────────────────────────────────
    hdr("MEMORY HEALTH")
    if DEVICE == "cuda":
        row("Peak VRAM Used",    f"{mem['peak_vram_mb']:.1f} MB")
        row("Reserved VRAM",     f"{mem['reserved_vram_mb']:.1f} MB")
        row("Fragmentation",     f"{mem['fragmentation_pct']:.1f}%")
        row("Allocation Churn",  mem["allocation_churn"])
    else:
        row("CPU Allocations",   f"{mem['total_cpu_alloc_mb']:.2f} MB")
    row("Memory Score",      f"{mem['memory_score']:.1f}/100")

    # ── GPU Efficiency ──────────────────────────────────────────────────────
    if gpu.get("available"):
        hdr("GPU EFFICIENCY")
        row("GPU Active",         f"{gpu['gpu_active_pct']:.1f}%")
        row("GPU Idle",           f"{gpu['gpu_idle_pct']:.1f}%")
        row("Compute-Bound Est.", f"{gpu['compute_bound_estimate']:.1f}%")
        row("Memory-Bound Est.",  f"{gpu['memory_bound_estimate']:.1f}%")
        row("Tensor Core Use",    f"{gpu['tensor_core_estimate']:.1f}% (proxy)")
        print(f"\n  {gpu['narrative']}")

    # ── Operator Breakdown ──────────────────────────────────────────────────
    hdr(f"OPERATOR CATEGORY BREAKDOWN  (top {TOP_OPERATORS} ops)")
    for cat, info in ops["category_breakdown"].items():
        bar_len = int(info["percentage"] / 100 * 30)
        bar     = "▬" * bar_len
        print(f"  {cat:<20} {info['percentage']:5.1f}%  {bar}  ({info['total_ms']:.2f} ms)")

    # ── Transformer ─────────────────────────────────────────────────────────
    tr = payload["transformer_analysis"]
    if tr.get("detected"):
        hdr("TRANSFORMER-SPECIFIC ANALYSIS")
        row("Attention runtime %", f"{tr['attention_pct']:.1f}%")
        row("GEMM runtime %",      f"{tr['matmul_pct']:.1f}%")
        row("Attention dominant",  "Yes ⚠" if tr["attention_dominant"] else "No")
        row("KV cache pressure",   "Yes ⚠" if tr["kv_cache_pressure"]  else "No")
        row("Reshape overhead",    "Yes"   if tr["reshape_overhead"]    else "No")
        for sig in tr.get("signals", []):
            print(f"\n  → {sig}")

    # ── Footer ──────────────────────────────────────────────────────────────
    print("\n" + "═" * W)
    print("  Advanced diagnostics (raw operator table, trace) saved to JSON.")
    print("═" * W)
    print()
    print("  ┌─────────────────────────────────────────────────────────────────┐")
    print("  │  View full interactive dashboard in your browser:               │")
    print("  │                                                                 │")
    print("  │    ➜   http://127.0.0.1:5000                                    │")
    print("  │                                                                 │")
    print("  │  Not running yet?  python web/app.py                            │")
    print("  └─────────────────────────────────────────────────────────────────┘")
    print()

    # Try to auto-open the browser (non-blocking)
    import webbrowser, threading
    def _open_browser():
        import time as _t; _t.sleep(1)
        try:
            webbrowser.open("http://127.0.0.1:5000")
        except Exception:
            pass
    threading.Thread(target=_open_browser, daemon=True).start()
    print("  [browser] Attempting to open dashboard automatically …")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Model Inference Intelligence Profiler")
    parser.add_argument("--model", required=True, help="HuggingFace Hub ID or local model path")
    parser.add_argument("--input", default="The quick brown fox jumps over the lazy dog.",
                        help="Text input for inference")
    args = parser.parse_args()

    print(f"[init] Device: {DEVICE.upper()}")
    print(f"[init] Loading model: {args.model}")

    model, tokenizer = load_model(args.model)
    inputs = preprocess(args.input, tokenizer)

    # Collect timed latencies
    for _ in range(WARMUP_RUNS):
        timed_inference(model, inputs)

    print(f"[bench] Running {TIMED_RUNS} timed inference passes …")
    latencies = [timed_inference(model, inputs) for _ in range(TIMED_RUNS)]

    # Profiler trace
    prof = run_profiler(model, inputs)

    # Build intelligence payload
    payload = build_payload(latencies, prof, args.model, args.input)

    # Persist raw operator table text in advanced diagnostics
    sort_key = "cuda_time_total" if DEVICE == "cuda" else "cpu_time_total"
    payload["advanced_diagnostics"]["operator_table_text"] = (
        prof.key_averages().table(sort_by=sort_key, row_limit=TOP_OPERATORS)
    )

    write_profile_json(payload)
    print_terminal_report(payload)


if __name__ == "__main__":
    main()