"""
OptimizationPlan — the normalized, tool-agnostic description of a chosen
optimization combination.

The Pareto engine picks a winning combo of strategies; each strategy then
*contributes* its settings to a single OptimizationPlan (see
BaseStrategy.contribute_to_plan). Exporters (vLLM, TensorRT-LLM, HF) read this
one object and translate it into concrete config files — so the mapping from
"what we decided" to "how each tool spells it" lives in exactly one place per
tool, never scattered across strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OptimizationPlan:
    """Tool-agnostic recipe produced by the Pareto winner."""

    model_source: str

    # Precision / quantization ------------------------------------------------
    dtype: str = "float16"                      # float32 | float16 | bfloat16
    quantization: Optional[str] = None          # int4_bnb | int8_bnb | gptq | awq | fp8 | int8_w8a8 | int8_dynamic
    quant_bits: Optional[int] = None            # 4 | 8 | None
    quant_group_size: Optional[int] = None      # e.g. 128 for GPTQ/AWQ

    # Attention / kernels -----------------------------------------------------
    attn_implementation: Optional[str] = None   # flash_attention_2 | sdpa | eager
    torch_compile: Optional[str] = None          # reduce-overhead | default | max-autotune

    # KV cache ----------------------------------------------------------------
    kv_cache: bool = True
    kv_cache_dtype: Optional[str] = None         # auto | fp8 | fp16

    # Decoding strategy -------------------------------------------------------
    speculative: Optional[dict] = None           # {"draft_model": ..., "num_speculative_tokens": ...}

    # Sparsity / pruning ------------------------------------------------------
    sparsity: Optional[str] = None               # "2:4" | "unstructured-0.5" | None

    # Context / provenance ----------------------------------------------------
    strategies: list[str] = field(default_factory=list)
    objectives: dict = field(default_factory=dict)   # measured metrics from the winning combo
    notes: list[str] = field(default_factory=list)
    device: str = "cpu"

    def note(self, message: str) -> None:
        if message not in self.notes:
            self.notes.append(message)

    def to_dict(self) -> dict:
        return {
            "model_source": self.model_source,
            "device": self.device,
            "strategies": self.strategies,
            "precision": {
                "dtype": self.dtype,
                "quantization": self.quantization,
                "quant_bits": self.quant_bits,
                "quant_group_size": self.quant_group_size,
            },
            "attention": {
                "attn_implementation": self.attn_implementation,
                "torch_compile": self.torch_compile,
            },
            "kv_cache": {
                "enabled": self.kv_cache,
                "dtype": self.kv_cache_dtype,
            },
            "speculative": self.speculative,
            "sparsity": self.sparsity,
            "objectives": self.objectives,
            "notes": self.notes,
        }
