"""
Pareto Optimization Engine
--------------------------
For each combination of selected strategies:
  1. Loads and mutates the model according to the strategy
  2. Runs the profiler to collect objectives
  3. Runs a Pareto frontier filter to return non-dominated combos

Objectives (per run):
  - throughput       (samples/sec)   → maximize
  - p95_latency_ms                   → minimize
  - peak_memory_mb   (VRAM or CPU)   → minimize
  - overall_health   (0–100 score)   → maximize
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from itertools import combinations
from profiler.profiler import (
    load_model, preprocess,
    WARMUP_RUNS, TIMED_RUNS,
    timed_inference, run_profiler, build_payload,
    DEVICE,
    write_profile_json,
)
from datetime import datetime
from strategies.flash_attention import apply_flash_attention  
from strategies.kv_cache   import apply_kv_cache  
from strategies.quantization   import apply_quantization  
from strategies.flash_attention   import apply_flash_attention  
from strategies.torch_compile import apply_torch_compile





# ---------------------------------------------------------------------------
# Objective extraction
# ---------------------------------------------------------------------------

OBJECTIVES = ["throughput", "p95_latency_ms", "peak_memory_mb", "overall_health"]
# Directions align with OBJECTIVES list
DIRECTIONS = ["max", "min", "min", "max"]


def extract_objectives(payload: dict) -> dict:
    """Pull the 4 scalar objectives out of a build_payload result."""
    mem = payload["memory_health"]

    # Use VRAM on GPU, CPU alloc on CPU
    if DEVICE == "cuda":
        memory_mb = mem["peak_vram_mb"]
    else:
        memory_mb = mem["total_cpu_alloc_mb"]

    return {
        "throughput":      payload["throughput"]["samples_per_sec"],
        "p95_latency_ms":  payload["latency"]["p95_ms"],
        "peak_memory_mb":  memory_mb,
        "overall_health":  payload["health_scores"]["overall"]["score"],
    }


def objectives_as_vector(obj: dict) -> list:
    """Return objectives in the canonical order that DIRECTIONS refers to."""
    return [obj[k] for k in OBJECTIVES]


# ---------------------------------------------------------------------------
# Strategy application
# ---------------------------------------------------------------------------

# Maps strategy name → the mutator function from strategies.py
# Each mutator should accept (model, tokenizer) and return (model, tokenizer)
STRATEGY_REGISTRY = {
    "flash_attention": apply_flash_attention,   # defined in strategies.py
    "kv_cache":        apply_kv_cache,
    "quantization":    apply_quantization,
    "torch_compile":   apply_torch_compile,
}


def apply_strategies(model, tokenizer, strategy_combo: tuple):
    """
    Apply every strategy in the combo sequentially.
    Returns the mutated (model, tokenizer).
    """
    for name in strategy_combo:
        mutator = STRATEGY_REGISTRY.get(name)
        if mutator is None:
            raise ValueError(f"Unknown strategy: '{name}'. "
                             f"Available: {list(STRATEGY_REGISTRY)}")
        model, tokenizer = mutator(model, tokenizer)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Strategy combo builder
# ---------------------------------------------------------------------------

ALL_STRATEGIES = ["flash_attention", "kv_cache", "quantization", "torch_compile"]


def strategy_combos(selected: list[str]) -> list[tuple]:
    """
    Return all non-empty subsets of the intersection of `selected`
    with the known strategy list, in increasing combo length.
    """
    valid = [s for s in ALL_STRATEGIES if s in selected]
    bucket = []
    for r in range(1, len(valid) + 1):
        bucket.extend(combinations(valid, r))
    return bucket


# ---------------------------------------------------------------------------
# Profiling loop
# ---------------------------------------------------------------------------

def profile_combos(
    strategy_bucket: list[tuple],
    model_source: str,
    input_text: str,
) -> dict[tuple, dict]:
    """
    For every strategy combo:
      - fresh model load (avoids strategy bleed-over between runs)
      - apply strategies
      - warmup + timed inference
      - profiler trace
      - build payload → extract objectives

    Returns:
        {
          ("flash_attention",): {
              "objectives": {"throughput": ..., "p95_latency_ms": ..., ...},
              "payload":    <full build_payload dict>,
          },
          ...
        }
    """
    results = {}
    optimization_run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")

    for combo in strategy_bucket:
        label = combo if combo else ("baseline",)
        print(f"\n[engine] Profiling combo: {label}")

        # --- Fresh model load ---
        model, tokenizer = load_model(model_source)
        inputs = preprocess(input_text, tokenizer)

        # --- Apply strategies ---
        model, tokenizer = apply_strategies(model, tokenizer, combo)
        # Re-preprocess in case tokenizer changed (e.g. quantization adds pad tokens)
        inputs = preprocess(input_text, tokenizer)

        # --- Warmup ---
        for _ in range(WARMUP_RUNS):
            timed_inference(model, inputs)

        # --- Timed runs ---
        print(f"[engine] Running {TIMED_RUNS} timed passes …")
        latencies = [timed_inference(model, inputs) for _ in range(TIMED_RUNS)]

        # --- Profiler trace ---
        prof = run_profiler(model, inputs)

        # --- Build payload & extract objectives ---
        payload = build_payload(
            latencies,
            prof,
            model_source,
            input_text,
            strategy_combo=list(combo),
            optimization_run_id=optimization_run_id,
        )
        write_profile_json(payload, filename_prefix="optimization", update_latest=False)
        objectives = extract_objectives(payload)

        results[combo] = {
            "objectives": objectives,
            "payload":    payload,
        }

        print(f"[engine] {label} → {objectives}")

    return results


# ---------------------------------------------------------------------------
# Pareto dominance
# ---------------------------------------------------------------------------

def dominates(pi: list, pj: list, directions: list[str]) -> bool:
    """
    Return True if solution pi dominates pj:
      - pi is no worse than pj in every objective
      - pi is strictly better in at least one objective
    """
    at_least_one_better = False

    for vi, vj, direction in zip(pi, pj, directions):
        if direction == "max":
            if vi > vj:
                at_least_one_better = True
            elif vi < vj:
                return False          # pi is worse here → cannot dominate
        else:  # "min"
            if vi < vj:
                at_least_one_better = True
            elif vi > vj:
                return False

    return at_least_one_better


def pareto_frontier(
    profiles: dict[tuple, dict],
    directions: list[str] = None,
) -> list[dict]:
    """
    Filter `profiles` down to the non-dominated (Pareto-optimal) set.

    Args:
        profiles:   output of profile_combos()
        directions: per-objective direction list aligned with OBJECTIVES.
                    Defaults to the module-level DIRECTIONS.

    Returns:
        List of dicts, one per non-dominated combo:
        [
          {
            "combo":      ("flash_attention", "kv_cache"),
            "objectives": {"throughput": ..., "p95_latency_ms": ..., ...},
            "payload":    <full profiler payload>,
          },
          ...
        ]
    """
    if directions is None:
        directions = DIRECTIONS

    combos = list(profiles.keys())
    vectors = [objectives_as_vector(profiles[c]["objectives"]) for c in combos]

    n = len(combos)
    dominated = [False] * n

    for i in range(n):
        if dominated[i]:
            continue
        for j in range(n):
            if i != j and not dominated[j]:
                if dominates(vectors[j], vectors[i], directions):
                    dominated[i] = True
                    break

    return [
        {
            "combo":      combos[i],
            "objectives": profiles[combos[i]]["objectives"],
            "payload":    profiles[combos[i]]["payload"],
        }
        for i in range(n)
        if not dominated[i]
    ]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_engine(
    selected: list[str],
    model_source: str,
    input_text: str,
    directions: list[str] = None,
) -> list[dict]:
    """
    Full pipeline: combo generation → profiling → Pareto filter.

    Returns the Pareto-optimal fronts with their objectives.
    """
    bucket   = strategy_combos(selected)
    profiles = profile_combos(bucket, model_source, input_text)
    fronts   = pareto_frontier(profiles, directions)

    print("\n" + "=" * 60)
    print(f"[engine] Pareto-optimal combos ({len(fronts)} of {len(bucket)}):")
    for f in fronts:
        print(f"  {f['combo']}")
        for k, v in f["objectives"].items():
            print(f"    {k:<20} {v}")
    print("=" * 60)

    return fronts



if __name__ == "__main__":
    print("=" * 40)

    fronts = run_engine(
        selected     = ["flash_attention", "kv_cache", "quantization"],
        model_source = "gpt2",
        input_text   = "write a poem on 'I miss you'",
    )
    print("=" * 40)
    print(fronts)
