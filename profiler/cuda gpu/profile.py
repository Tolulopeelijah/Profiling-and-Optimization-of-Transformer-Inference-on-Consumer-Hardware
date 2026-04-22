from cli.window_terminal import model_path, input_
from demo_models.cnn import ImageClassifier
# from ..cli import window_terminal
import torch 
from torch.profiler import profile, record_function, ProfilerActivity
from pathlib import Path 
from torchvision import transforms 
from PIL import Image


model_path = Path(f'demo_models/{model_path}')
model = ImageClassifier(input_channels=1, img_size=28, num_classes=3) 
model.load_state_dict(torch.load(model_path))
model.eval()  


inputs = input_

with profile(
    activities=[ProfilerActivity.CPU,],
                # ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    with_flops=True,
    with_modules=False, 
    experimental_config=None, 
    execution_trace_observer=None, 
    acc_events=False, 
    custom_trace_id_callback=None, 
    ) as prof:

    with record_function("model_inference"):

        img = Image.open(inputs)
        transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.Grayscale(),  
            transforms.ToTensor()
        ])
        im = transform(img)  
        im = im.unsqueeze(0)  
        output = model(im)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


"""
CUDA GPU Profiler
-----------------
Profiles a saved PyTorch model on NVIDIA GPU using torch.profiler.
Model path and input image are provided via CLI imports.

Requirements:
    pip install torch torchvision pillow

Usage:
    Configured via cli.window_terminal (model_path, input_)
"""

import time
import statistics
from pathlib import Path

import torch
from torch.profiler import profile, record_function, ProfilerActivity
from torchvision import transforms
from PIL import Image

from cli.window_terminal import model_path, input_
from demo_models.cnn import ImageClassifier


# ─── Device Setup ─────────────────────────────────────────────────────────────

def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[device] NVIDIA GPU detected : {props.name}")
        print(f"         Total memory        : {props.total_memory / 1e9:.2f} GB")
        print(f"         Compute capability  : {props.major}.{props.minor}")
    else:
        device = torch.device("cpu")
        print("[device] No CUDA GPU found — running on CPU.")
        print("         Note: cuda_time_total metrics will be empty.")
    return device


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    model = ImageClassifier(input_channels=1, img_size=28, num_classes=3)
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[loader] Model loaded from : {path}")
    return model


# ─── Input Preprocessing ──────────────────────────────────────────────────────

# Define transform once, outside profiling context — we want to profile
# inference only, not image loading and preprocessing.
TRANSFORM = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(),
    transforms.ToTensor(),
])


def preprocess(image_path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img)          # shape: [1, 28, 28]
    tensor = tensor.unsqueeze(0)     # shape: [1, 1, 28, 28]
    return tensor.to(device)


# ─── Timing Helpers ───────────────────────────────────────────────────────────

def sync(device: torch.device):
    """Synchronise CUDA stream before timing so wall-clock is accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed_inference(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device) -> float:
    """Single inference pass — returns wall-clock latency in ms."""
    sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(tensor)
    sync(device)
    return (time.perf_counter() - t0) * 1000


# ─── Profiling ────────────────────────────────────────────────────────────────

WARMUP_RUNS = 5
TIMED_RUNS  = 20


def warmup(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device):
    print(f"\n[profile] Warming up for {WARMUP_RUNS} runs...")
    for _ in range(WARMUP_RUNS):
        timed_inference(model, tensor, device)


def run_profiler(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
):
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    print(f"[profile] Running torch.profiler trace...")
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        with record_function("model_inference"):
            with torch.no_grad():
                _ = model(tensor)

    return prof


def run_timed(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
) -> list[float]:
    print(f"[profile] Collecting {TIMED_RUNS} timed runs...")
    return [timed_inference(model, tensor, device) for _ in range(TIMED_RUNS)]


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(device: torch.device, latencies: list[float], prof):
    mean   = statistics.mean(latencies)
    median = statistics.median(latencies)
    stdev  = statistics.stdev(latencies) if len(latencies) > 1 else 0.0

    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"

    print("\n" + "=" * 60)
    print("  CUDA GPU Profiling Report")
    print("=" * 60)
    print(f"  Device         : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  Model          : {model_path}")
    print(f"  Input          : {input_}")
    print(f"  Warmup runs    : {WARMUP_RUNS}")
    print(f"  Timed runs     : {TIMED_RUNS}")
    print("-" * 60)
    print(f"  Mean latency   : {mean:.3f} ms")
    print(f"  Median latency : {median:.3f} ms")
    print(f"  Std deviation  : {stdev:.3f} ms")
    print(f"  Min latency    : {min(latencies):.3f} ms")
    print(f"  Max latency    : {max(latencies):.3f} ms")
    print(f"  Throughput     : {1000 / mean:.2f} samples/sec")
    print("=" * 60)

    print(f"\n[profiler] Operator breakdown (sorted by {sort_key}):\n")
    print(prof.key_averages().table(sort_by=sort_key, row_limit=20))


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # 1. Device
    device = resolve_device()

    # 2. Model
    full_model_path = Path(f"demo_models/{model_path}")
    model = load_model(full_model_path, device)

    # 3. Preprocess input (outside profiling window)
    tensor = preprocess(input_, device)

    # 4. Warmup — critical to avoid cold-start bias
    warmup(model, tensor, device)

    # 5. Detailed profiler trace (single representative pass)
    prof = run_profiler(model, tensor, device)

    # 6. Statistical timing (multiple passes)
    latencies = run_timed(model, tensor, device)

    # 7. Report
    print_report(device, latencies, prof)


if __name__ == "__main__":
    main()