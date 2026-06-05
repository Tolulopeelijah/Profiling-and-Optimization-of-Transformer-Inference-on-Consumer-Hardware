---
name: refactor-decisions
description: Architecture decisions for the 2026 optimizer refactor (plugin model, exporters, new techniques)
metadata:
  type: project
---

User-approved decisions for the optimizer refactor (2026-05-31):
- **Plugin architecture**: shared `optimization/runtime.py` (device/memory/inference helpers) + `BaseStrategy` ABC + decorator registry. Adding an optimization = subclass + `@register`. Preserve existing public APIs (`apply_X`, `run_engine`) so nothing breaks.
- **New techniques to add**: GPTQ, AWQ, FP8, INT8 (W8A8), speculative decoding, pruning/2:4 sparsity. Register + config-gen even though they skip on the CPU-only box.
- **Config exporters**: vLLM (serve cmd + engine args), TensorRT-LLM (build config json), HF Transformers/Optimum (from_pretrained snippet). Driven by a normalized `OptimizationPlan` dataclass that the Pareto winner populates.
- **Docs**: `docs/` with systems design, optimization-adding protocol, roadmap/suggestions, usage.

Constraint the user emphasized: **clean up without breaking** the working profiler/pareto/web flow.
See [[project-overview]].
