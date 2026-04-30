"""
CUDA/CPU Model Profiler
-----------------------
Prints concise profiling summary to terminal and writes full details to JSON
for browser rendering.
"""

import json
import argparse
import importlib.util
import statistics
import sys
import sysconfig
import time
from datetime import datetime
from pathlib import Path



import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function
from torchvision import transforms

WARMUP_RUNS = 5
TIMED_RUNS = 20
TOP_OPERATORS = 25

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_OUTPUT_DIR = PROJECT_ROOT / "web" / "data" / "profiles"
LATEST_PROFILE_JSON = PROFILE_OUTPUT_DIR / "latest_profile.json"
HISTORY_DIR = PROFILE_OUTPUT_DIR / "history"

# Ensure project root can be imported when script is run directly.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_models.cnn import ImageClassifier


def resolve_inputs() -> tuple[str, str]:
    """
    Resolve model/input args robustly:
    1) local argparse for direct script usage
    2) fallback to cli.window_terminal if args are omitted
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", "-model_path", dest="model_path")
    parser.add_argument("--i", "-input", dest="input_")
    args = parser.parse_args()

    model_arg = args.model_path
    input_arg = args.input_

    if model_arg and input_arg:
        return model_arg, input_arg

    try:
        from cli.window_terminal import input_ as fallback_input
        from cli.window_terminal import model_path as fallback_model
    except Exception:
        fallback_input = None
        fallback_model = None

    model_final = model_arg or fallback_model
    input_final = input_arg or fallback_input

    if not model_final or not input_final:
        raise ValueError(
            "Missing required args. Run with: "
            "python profiler/cuda_gpu/profile.py --m <model_file> --i <image_path>"
        )
    return model_final, input_final

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((28, 28)),
        transforms.Grayscale(),
        transforms.ToTensor(),
    ]
)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[device] NVIDIA GPU detected : {props.name}")
        print(f"         Total memory        : {props.total_memory / 1e9:.2f} GB")
        print(f"         Compute capability  : {props.major}.{props.minor}")
    else:
        device = torch.device("cpu")
        print("[device] CUDA not found; profiling on CPU.")
    return device


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    model = ImageClassifier(input_channels=1, img_size=28, num_classes=3)
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[loader] Model loaded from: {path}")
    return model


def preprocess(image_path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)
    return tensor.to(device)


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed_inference(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device) -> float:
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        _ = model(tensor)
    sync(device)
    return (time.perf_counter() - start) * 1000


def warmup(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device):
    print(f"[profile] Warming up ({WARMUP_RUNS} runs)...")
    for _ in range(WARMUP_RUNS):
        timed_inference(model, tensor, device)


def run_profiler(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device):
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    print("[profile] Capturing detailed torch profiler trace...")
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


def run_timed(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device) -> list[float]:
    print(f"[profile] Running timed benchmark ({TIMED_RUNS} runs)...")
    return [timed_inference(model, tensor, device) for _ in range(TIMED_RUNS)]


def parse_profiler_operators(prof, device: torch.device) -> list[dict]:
    operators = []
    for evt in prof.key_averages():
        operators.append(
            {
                "name": evt.key,
                "calls": int(evt.count),
                "cpu_time_total_ms": round(evt.cpu_time_total / 1000.0, 4),
                "self_cpu_time_total_ms": round(evt.self_cpu_time_total / 1000.0, 4),
                "cuda_time_total_ms": round(getattr(evt, "cuda_time_total", 0.0) / 1000.0, 4),
                "self_cuda_time_total_ms": round(getattr(evt, "self_cuda_time_total", 0.0) / 1000.0, 4),
                "cpu_memory_self_bytes": int(getattr(evt, "self_cpu_memory_usage", 0)),
                "cuda_memory_self_bytes": int(getattr(evt, "self_cuda_memory_usage", 0)),
            }
        )

    sort_key = "cuda_time_total_ms" if device.type == "cuda" else "cpu_time_total_ms"
    operators.sort(key=lambda item: item.get(sort_key, 0.0), reverse=True)
    return operators[:TOP_OPERATORS]


def build_profile_payload(
    device: torch.device,
    latencies: list[float],
    prof,
    model_path_arg: str,
    input_arg: str,
) -> dict:
    mean = statistics.mean(latencies)
    median = statistics.median(latencies)
    stdev = statistics.stdev(latencies) if len(latencies) > 1 else 0.0
    summary = {
        "mean_latency_ms": round(mean, 4),
        "median_latency_ms": round(median, 4),
        "std_latency_ms": round(stdev, 4),
        "min_latency_ms": round(min(latencies), 4),
        "max_latency_ms": round(max(latencies), 4),
        "throughput_samples_per_sec": round(1000.0 / mean, 4) if mean else 0.0,
    }

    return {
        "meta": {
            "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "model_path_arg": model_path_arg,
            "input_path_arg": input_arg,
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
        },
        "summary": summary,
        "latencies_ms": [round(v, 4) for v in latencies],
        "operators": parse_profiler_operators(prof, device),
    }


def write_profile_json(payload: dict):
    PROFILE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    history_file = HISTORY_DIR / f"profile_{timestamp}.json"

    with history_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with LATEST_PROFILE_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[output] Latest profile JSON: {LATEST_PROFILE_JSON}")
    print(f"[output] Historical profile : {history_file}")


def print_terminal_report(device: torch.device, payload: dict, prof):
    summary = payload["summary"]
    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"

    print("\n" + "=" * 64)
    print("  Model Profiling Summary (Terminal)")
    print("=" * 64)
    print(f"  Device          : {payload['meta']['device_name']} ({payload['meta']['device']})")
    print(f"  Model arg       : {payload['meta']['model_path_arg']}")
    print(f"  Input arg       : {payload['meta']['input_path_arg']}")
    print(f"  Warmup runs     : {payload['meta']['warmup_runs']}")
    print(f"  Timed runs      : {payload['meta']['timed_runs']}")
    print("-" * 64)
    print(f"  Mean latency    : {summary['mean_latency_ms']:.4f} ms")
    print(f"  Median latency  : {summary['median_latency_ms']:.4f} ms")
    print(f"  Std dev         : {summary['std_latency_ms']:.4f} ms")
    print(f"  Min latency     : {summary['min_latency_ms']:.4f} ms")
    print(f"  Max latency     : {summary['max_latency_ms']:.4f} ms")
    print(f"  Throughput      : {summary['throughput_samples_per_sec']:.4f} samples/sec")
    print("=" * 64)
    print(f"\n[profiler] Top operators (sorted by {sort_key}):\n")
    print(prof.key_averages().table(sort_by=sort_key, row_limit=20))
    print("\n[web] Start browser UI with: python web/app.py")


def main():
    model_path_arg, input_arg = resolve_inputs()
    device = resolve_device()
    full_model_path = Path(f"demo_models/{model_path_arg}")
    model = load_model(full_model_path, device)
    tensor = preprocess(input_arg, device)

    warmup(model, tensor, device)
    prof = run_profiler(model, tensor, device)
    latencies = run_timed(model, tensor, device)

    payload = build_profile_payload(device, latencies, prof, model_path_arg, input_arg)
    write_profile_json(payload)
    print_terminal_report(device, payload, prof)


if __name__ == "__main__":
    main()
