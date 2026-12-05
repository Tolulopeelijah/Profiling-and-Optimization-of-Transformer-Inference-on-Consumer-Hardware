# Project Run Guide

This document explains how to run each part of the project, how to inspect profiling output in a browser, and what features are currently implemented.

## 1) Project Structure (Current)

- `optimization/`
  - `Quantization.py` - quantization strategy benchmarking (FP32/FP16/BF16/INT8/INT4 paths).
  - `Flash_attention.py` - attention backend benchmarking (eager/SDPA/FlashAttention-2).
  - `kv_cache.py` - KV-cache on/off benchmarking for autoregressive generation.
- `profiler/`
  - `cuda_gpu/profile.py` - profiler pipeline for CNN inference (torch profiler + latency stats).
  - `apple_silicon/profile.py` - placeholder (currently empty).
  - `intel_xpu/profile.py` - placeholder (currently empty).
- `pareto/`
  - `engine.py` - placeholder (currently empty).
  - `metrics.py` - placeholder (currently empty).
- `demo_models/cnn.py`
  - Defines `ImageClassifier` and writes a sample `model.pt`.
- `ricerca/`
  - Python CLI entry point for standalone profiling and Pareto optimization runs.
- `web/app.py`
  - Placeholder (currently empty).

## 2) Environment Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio transformers pillow
```

## 2.1) Using the Ricerca CLI

Run a standalone profile:

```bash
python -m ricerca profile --model gpt2 --input "explain flash attention"
```

Profile strategy combinations and persist Pareto-ready records:

```bash
python -m ricerca optimize --model gpt2 --input "explain flash attention" \
  --strategies flash_attention kv_cache quantization
```

Optional dependencies for extended functionality:

```powershell
pip install bitsandbytes optimum
pip install flash-attn --no-build-isolation
```

Notes:
- `flash-attn` usually requires Linux/CUDA + Ampere-or-newer NVIDIA GPU.
- `bitsandbytes` features are typically CUDA-focused.
- On CPU-only machines, some modes will be skipped automatically.

## 3) Generate Demo CNN Weights (if needed)

`demo_models/cnn.py` saves a state dict file named `model.pt` when executed.

```powershell
python demo_models/cnn.py
```

Then place or copy the output into `demo_models/` as needed so the CUDA profiler script can load it.

## 4) Running the Optimization Modules

Important: these modules import `model_path` and `input_` from `cli/window_terminal.py`.  
Pass arguments in this format:

```powershell
python <module_path> --m <model_path_or_hf_id> --i <input_text_or_file>
```

### 4.1 Quantization Strategy

```powershell
python optimization/Quantization.py --m "gpt2" --i "Explain quantum computing in simple terms."
```

What it does:
- Loads model/tokenizer (HF ID or local path).
- Profiles multiple quantization levels.
- Prints latency, memory, throughput, and recommendations.
- Produces Pareto-ready metrics in-memory via `QuantComparison`.

### 4.2 Flash Attention Strategy

```powershell
python optimization/Flash_attention.py --m "gpt2" --i "Write a short story opening."
```

What it does:
- Compares attention backends across sequence lengths (`128, 256, 512, 1024`).
- Backends: eager, SDPA, FlashAttention-2.
- Reports speedup, memory, throughput, and backend recommendations.

### 4.3 KV Cache Strategy

```powershell
python optimization/kv_cache.py --m "gpt2" --i "The future of AI in healthcare is"
```

What it does:
- Runs generation with `use_cache=False` and `use_cache=True`.
- Compares latency, throughput, and memory overhead.
- Returns a rule-based recommendation on whether KV cache is worthwhile.

## 5) Running the CUDA Profiler

Command pattern:

```powershell
python profiler/cuda_gpu/profile.py --m "<model_filename_in_demo_models>" --i "<image_path>"
```

Example:

```powershell
python profiler/cuda_gpu/profile.py --m "model.pt" --i "assets/pic.jpg"
```

What it does:
- Loads `demo_models/ImageClassifier`.
- Preprocesses the image to grayscale `28x28`.
- Runs warmup + timed inference.
- Runs `torch.profiler` and prints operator breakdown table.

## 6) Viewing Profiling in a Web Browser

The current `profiler/cuda_gpu/profile.py` prints profiler tables to terminal but does not yet export trace files.  
To view profiling in a browser (TensorBoard), use this quick workflow:

1. Add trace export inside `run_profiler(...)`:

```python
prof.export_chrome_trace("trace_cuda.json")
```

or for TensorBoard:

```python
from torch.profiler import tensorboard_trace_handler

with profile(
    activities=activities,
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    with_flops=True,
    on_trace_ready=tensorboard_trace_handler("./tb_logs/cnn_profile"),
) as prof:
    with record_function("model_inference"):
        with torch.no_grad():
            _ = model(tensor)
```

2. Run profiler script again.
3. Launch TensorBoard:

```powershell
pip install tensorboard
tensorboard --logdir .\tb_logs
```

4. Open [http://localhost:6006](http://localhost:6006) in your browser.

That gives you web-based timeline/operator profiling.

## 7) Current Built-In Functionalities

### Optimization Features
- Multi-level quantization benchmarking:
  - FP32 baseline
  - FP16, BF16
  - INT8 dynamic quantization
  - BitsAndBytes INT8/INT4 (if CUDA + package available)
  - INT8 static path currently marked as unsupported with clear warning.
- Attention optimization benchmarking:
  - Eager vs SDPA vs FlashAttention-2
  - Sequence-length sweep for fair comparison.
- KV cache optimization benchmarking:
  - Cache off/on comparison for autoregressive models.

### Profiling Features
- CUDA/CPU activity profiling using `torch.profiler`.
- Warmup + repeated timing runs for stable latency stats.
- Operator-level table sorted by CUDA or CPU time.

### Model and Input Handling
- Accepts local model path or HuggingFace model ID in optimization modules.
- Accepts raw input text or file path for prompt-based modules.
- Demo CNN pipeline supports image file input.

### Device Awareness
- Automatic detection for CUDA/XPU/MPS/CPU in optimization modules.
- Graceful skip behavior when hardware/software requirements are not met.

## 8) Known Placeholders / Incomplete Areas

- `web/app.py` is currently empty (no running web UI yet).
- `pareto/engine.py` and `pareto/metrics.py` are placeholders.
- `optimization/base.py` is empty.
- `profiler/apple_silicon/profile.py` and `profiler/intel_xpu/profile.py` are placeholders.

## 9) Troubleshooting

- `ModuleNotFoundError`: ensure virtual env is activated and dependencies are installed.
- CUDA unavailable:
  - verify GPU driver and CUDA-enabled PyTorch install.
  - CUDA-only optimizations will be skipped on CPU.
- `flash-attn` install issues on Windows:
  - try running without FlashAttention-2 first.
  - use SDPA/eager benchmarks as fallback.
- Model loading errors:
  - if local path is used, verify files exist.
  - if HF ID is used, verify internet access and model name.

## 10) Recommended End-to-End Test Order

1. Create env and install dependencies.
2. Generate demo CNN weights (`python demo_models/cnn.py`).
3. Run CUDA profiler on sample image.
4. Run `kv_cache.py` with a small HF model (`gpt2`).
5. Run `Flash_attention.py`.
6. Run `Quantization.py`.
7. (Optional) enable TensorBoard trace export and inspect profiling in browser.

---

If you want, next step can be implementing `web/app.py` so profiling and optimization results are directly viewable from a browser UI without manual TensorBoard setup.
