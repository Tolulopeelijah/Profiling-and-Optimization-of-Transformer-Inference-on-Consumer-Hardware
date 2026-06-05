---
name: project-overview
description: What the final-year-project inference optimizer is and how its parts fit together
metadata:
  type: project
---

Final-year project = an **LLM/transformer inference optimization advisor**. Three pillars:
1. **Profiler** (`profiler/profiler.py`): runs torch.profiler on a HF model, emits intelligence JSON (latency percentiles, GPU/memory health, bottleneck diagnosis, opt opportunities) to `web/data/profiles/`.
2. **Optimization strategies** (`optimization/strategies/`): quantization, flash_attention, kv_cache, torch_compile. Each has a standalone benchmark sweep + an `apply_X(model, tokenizer)->(model, tokenizer)` engine adapter.
3. **Pareto engine** (`optimization/pareto/engine.py`): profiles every strategy combo, returns the non-dominated front over 4 objectives (throughput↑, p95 latency↓, peak mem↓, health↑).
4. **Web** (`web/app.py`): Flask + inline HTML/JS dashboard reading the profiler JSON.

Env here: **torch 2.9.1 CPU-only**, transformers 4.57.3, flask 3.1.3, Python 3.13. No CUDA — GPU-only techniques must gracefully skip locally but still produce recommendations + config files.

2026 refactor (user-approved): plugin architecture (BaseStrategy + registry), add GPTQ/AWQ/FP8/INT8-W8A8/speculative-decoding/pruning, add config exporters for vLLM + TensorRT-LLM + HF/Optimum, fix broken CLI, add `docs/`. See [[refactor-decisions]].
