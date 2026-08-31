"""Parameter count, FLOPs, and inference time (no torchsummary dependency)."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.models import build_model
from src.models.kan import KANLinear
from src.utils import get_device, save_json


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(model: nn.Module, window: int = C.WINDOW, device: torch.device | None = None) -> int:
    """Approximate FLOPs for one sample (batch=1). Conv/Linear count mul+add as 2."""
    device = device or next(model.parameters()).device
    flops = [0]

    def conv_hook(m: nn.Conv1d, inp, out):
        b, c_out, length = out.shape
        k = m.kernel_size[0]
        c_in = m.in_channels // m.groups
        flops[0] += 2 * b * c_out * length * k * c_in
        if m.bias is not None:
            flops[0] += b * c_out * length

    def linear_hook(m: nn.Linear, inp, out):
        b = out.shape[0]
        flops[0] += 2 * b * m.in_features * m.out_features
        if m.bias is not None:
            flops[0] += b * m.out_features

    def bn_hook(m: nn.BatchNorm1d, inp, out):
        flops[0] += 2 * out.numel()

    def kan_hook(m: KANLinear, inp, out):
        x = inp[0]
        b = x.shape[0]
        inn, outn = m.in_features, m.out_features
        gs, order = m.grid_size, m.spline_order
        flops[0] += 4 * b * inn
        flops[0] += 2 * b * inn * outn
        for k in range(1, order + 1):
            n_bases = gs + order + 1 - k
            flops[0] += b * inn * n_bases * 6
        flops[0] += 2 * b * inn * (gs + order) * outn
        flops[0] += b * outn

    handles = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.BatchNorm1d):
            handles.append(mod.register_forward_hook(bn_hook))
        elif isinstance(mod, KANLinear):
            handles.append(mod.register_forward_hook(kan_hook))

    model.eval()
    x = torch.randn(1, 1, window, device=device)
    with torch.no_grad():
        model(x, alpha=0.0)
    for h in handles:
        h.remove()
    return int(flops[0])


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def inference_ms(
    model: nn.Module,
    device: torch.device,
    window: int = C.WINDOW,
    n_warmup: int = 20,
    n_iter: int = 100,
) -> float:
    model.eval()
    x = torch.randn(1, 1, window, device=device)
    for _ in range(n_warmup):
        model(x, alpha=0.0)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        model(x, alpha=0.0)
    _sync(device)
    return (time.perf_counter() - t0) / n_iter * 1000.0


def measure_method(method: str, device: torch.device | None = None) -> dict:
    gpu = get_device()
    cpu = torch.device("cpu")
    model = build_model(
        method,
        C.NUM_CLASSES,
        kan_grid=C.KAN_GRID,
        kan_grid_head=C.KAN_GRID_HEAD,
        kan_order=C.KAN_SPLINE_ORDER,
    )
    params = count_params(model)
    model_cpu = model.to(cpu)
    flops = count_flops(model_cpu, device=cpu)
    t_cpu = inference_ms(model_cpu, cpu)

    t_gpu = None
    if gpu.type == "cuda":
        model_gpu = model.to(gpu)
        t_gpu = inference_ms(model_gpu, gpu)

    return {
        "method": method,
        "total_params": params,
        "flops": flops,
        "inference_ms_cpu": round(t_cpu, 4),
        "inference_ms_gpu": None if t_gpu is None else round(t_gpu, 4),
        "device_gpu": str(gpu) if gpu.type == "cuda" else None,
    }


def run_complexity(methods: list[str] | None = None) -> list[dict]:
    methods = methods or list(C.COMPLEXITY_METHODS)
    rows = [measure_method(m) for m in methods]
    from src.protocol import PROTOCOL_VERSION, protocol_logs

    out = protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "complexity.json"
    save_json(rows, out)
    print("\n===== Complexity =====", flush=True)
    print(f"{'method':16s} {'params':>12s} {'FLOPs':>14s} {'CPU ms':>10s} {'GPU ms':>10s}", flush=True)
    for r in rows:
        gpu = "n/a" if r["inference_ms_gpu"] is None else f"{r['inference_ms_gpu']:.3f}"
        print(
            f"{r['method']:16s} {r['total_params']:12,d} {r['flops']:14,d} "
            f"{r['inference_ms_cpu']:10.3f} {gpu:>10s}",
            flush=True,
        )
    print(f"Wrote {out}", flush=True)
    return rows
