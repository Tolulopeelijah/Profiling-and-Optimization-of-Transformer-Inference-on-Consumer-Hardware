"""
Speculative Decoding Optimization Strategy
---------------------------------------------
A small, cheap *draft* model proposes several tokens ahead; the large *target*
model verifies them in a single forward pass. Accepted tokens are emitted for
free, so wall-clock latency drops with **no change to the output distribution**
(greedy/assisted generation is exact). The win depends on draft acceptance rate.

This is a decoding-time technique, so unlike quantization it does not alter the
target model's weights. In the engine it attaches an assistant model to
generate() when a draft is supplied; for export it records the speculative
config that vLLM / TensorRT-LLM understand.

Engine usage:
    from optimization.strategies.speculative_decoding import apply_speculative_decoding
    model, tokenizer = apply_speculative_decoding(model, tokenizer, draft_model="distilgpt2")
"""

from __future__ import annotations

import argparse
import statistics
import warnings
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from optimization import runtime
from optimization.registry import register
from optimization.strategies.base import BaseStrategy


DEFAULT_NUM_SPECULATIVE_TOKENS = 5
# Sensible small draft models per family — used when none is supplied.
DEFAULT_DRAFTS = {
    "gpt2": "distilgpt2",
    "llama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen2": "Qwen/Qwen2-0.5B",
}

resolve_device = runtime.resolve_device
is_generative = runtime.is_generative


@dataclass
class SpeculativeResult:
    label: str
    latencies_ms: list[float] = field(default_factory=list)
    tokens_generated: int = 0
    draft_model: Optional[str] = None

    @property
    def _stats(self) -> runtime.LatencyStats:
        return runtime.LatencyStats(self.latencies_ms, self.tokens_generated)

    @property
    def mean_latency_ms(self) -> float:
        return self._stats.mean

    @property
    def throughput_tokens_per_sec(self) -> float:
        return self._stats.throughput_tps

    def to_dict(self) -> dict:
        return {"label": self.label, "draft_model": self.draft_model, **self._stats.as_dict()}


def suggest_draft_model(config) -> Optional[str]:
    """Pick a default draft checkpoint for the target's family, if known."""
    model_type = getattr(config, "model_type", "").lower()
    for family, draft in DEFAULT_DRAFTS.items():
        if family in model_type:
            return draft
    return None


# ─── Engine adapter ───────────────────────────────────────────────────────────
class _AssistedModel(torch.nn.Module):
    """Transparent wrapper injecting assistant_model into generate()."""

    def __init__(self, model: torch.nn.Module, assistant: torch.nn.Module):
        super().__init__()
        self._model = model
        self._assistant = assistant
        self.config = model.config

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        kwargs.setdefault("assistant_model", self._assistant)
        return self._model.generate(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._model, name)


def apply_speculative_decoding(model: torch.nn.Module, tokenizer, *,
                               draft_model: Optional[str] = None, **opts):
    """
    Engine adapter. Attaches a draft/assistant model for assisted generation.
    If no draft is supplied or loadable, returns the model unchanged (no-op safe).
    Note: only affects generate(); a forward-only profiler pass sees no change.
    """
    config = getattr(model, "config", None)
    if config is None or not is_generative(config):
        warnings.warn("[apply_speculative_decoding] non-generative model — skipping.")
        return model, tokenizer

    draft = draft_model or suggest_draft_model(config)
    if not draft:
        warnings.warn("[apply_speculative_decoding] no draft model for this family — skipping.")
        return model, tokenizer

    device = next(model.parameters()).device
    try:
        assistant = AutoModelForCausalLM.from_pretrained(
            draft, torch_dtype=next(model.parameters()).dtype).to(device).eval()
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"[apply_speculative_decoding] draft load failed ({exc}) — skipping.")
        return model, tokenizer

    print(f"[apply_speculative_decoding] Draft model: {draft}")
    return _AssistedModel(model, assistant), tokenizer


# ─── Standalone sweep ─────────────────────────────────────────────────────────
def run_speculative_strategy(
    model_path_override: Optional[str] = None,
    input_override: Optional[str] = None,
    draft_model: Optional[str] = None,
    warmup_runs: int = runtime.WARMUP_RUNS,
    timed_runs: int = runtime.TIMED_RUNS,
    max_new_tokens: int = runtime.MAX_NEW_TOKENS,
) -> dict:
    if not model_path_override or not input_override:
        raise ValueError("Pass model_path_override and input_override.")

    device = resolve_device()
    source = runtime.resolve_source(model_path_override)
    config = AutoConfig.from_pretrained(source)
    if not is_generative(config):
        raise ValueError("Speculative decoding requires a decoder-only model.")

    tokenizer = AutoTokenizer.from_pretrained(source)
    runtime.ensure_pad_token(tokenizer)
    draft = draft_model or suggest_draft_model(config)
    print(f"[speculative] Target: {config.model_type} | Draft: {draft}")

    base = AutoModelForCausalLM.from_pretrained(source, torch_dtype=runtime.pick_dtype(device))
    base = base.to(device).eval()
    inputs = runtime.tokenize(tokenizer, input_override, device)

    def bench(model, label, do_assist):
        res = SpeculativeResult(label=label, draft_model=draft if do_assist else None)
        for _ in range(warmup_runs):
            runtime.run_inference(model, inputs, device, generative=True, max_new_tokens=max_new_tokens)
        toks = []
        for _ in range(timed_runs):
            lat, t = runtime.run_inference(model, inputs, device, generative=True, max_new_tokens=max_new_tokens)
            res.latencies_ms.append(lat)
            toks.append(t)
        res.tokens_generated = int(statistics.mean(toks))
        return res

    baseline = bench(base, "baseline", False)
    results = {"baseline": baseline.to_dict()}

    assisted_model, _ = apply_speculative_decoding(base, tokenizer, draft_model=draft)
    if isinstance(assisted_model, _AssistedModel):
        assisted = bench(assisted_model, "speculative", True)
        results["speculative"] = assisted.to_dict()
        speedup = baseline.mean_latency_ms / assisted.mean_latency_ms if assisted.mean_latency_ms else 0
        results["latency_speedup"] = round(speedup, 3)
        print(f"\n[speculative] speedup: {speedup:.2f}x "
              f"(baseline {baseline.mean_latency_ms:.1f}ms vs {assisted.mean_latency_ms:.1f}ms)")
    else:
        results["speculative"] = {"skipped": True}
    return results


# ─── Strategy registration ────────────────────────────────────────────────────
@register
class SpeculativeDecodingStrategy(BaseStrategy):
    name = "speculative_decoding"
    summary = "Draft-model assisted generation — lower latency, exact (lossless) output."
    trade_offs = ("latency", "memory")   # extra memory for the draft model

    def apply(self, model, tokenizer, **opts):
        return apply_speculative_decoding(model, tokenizer, **opts)

    def is_available(self, device):
        return True, "decoding-time technique; benefit depends on draft acceptance rate"

    def sweep(self, model_source, input_text, **opts):
        return run_speculative_strategy(model_source, input_text, **opts)

    def contribute_to_plan(self, plan, device):
        draft = None
        try:
            cfg = AutoConfig.from_pretrained(plan.model_source)
            draft = suggest_draft_model(cfg)
        except Exception:  # noqa: BLE001
            pass
        plan.speculative = {
            "draft_model": draft,
            "num_speculative_tokens": DEFAULT_NUM_SPECULATIVE_TOKENS,
        }
        plan.note(f"Speculative decoding with draft={draft or '<choose one>'}.")


# ─── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path", required=True)
    parser.add_argument("--i", "-input", dest="input_", required=True)
    parser.add_argument("--draft", dest="draft_model", default=None)
    args = parser.parse_args()
    run_speculative_strategy(model_path_override=args.model_path,
                             input_override=args.input_, draft_model=args.draft_model)
