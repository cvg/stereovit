"""Latency and peak memory of one forward pass (batch 1), after warm-up.

    python scripts/benchmark.py --model stereovit-m [--compile] [--size 544x960] [--fp32]

The input is a random pair of --size (default: the model's inference size, which infer() resizes every pair to); the
model runs at that size. Median of --iters runs, timed with CUDA events around the network only.
"""
import argparse

import numpy as np
import torch

import stereovit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stereovit-m")
    ap.add_argument("--size", default=None, help="HxW, default: the inference size")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cudnn_sdpa", action="store_true")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(a.cudnn_sdpa)
    model = stereovit.load(a.model, dtype=torch.float32 if a.fp32 else torch.bfloat16, compile=a.compile)
    H, W = (int(v) for v in a.size.split("x")) if a.size else model.config["train_shape"]
    dt = next(model.parameters()).dtype
    left, right = (torch.randn(1, 3, H, W, device="cuda", dtype=dt) for _ in range(2))
    run = (lambda: model.forward_compiled(left, right)) if a.compile else (lambda: model(left, right)["disp"])
    torch.cuda.reset_peak_memory_stats()   # before warm-up: compiled runs allocate their CUDA-graph memory there
    with torch.inference_mode():
        for _ in range(a.warmup):
            run()
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); run(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    print(f"{a.model} {H}x{W} {'fp32' if a.fp32 else 'bf16'}{' compiled' if a.compile else ''}{' cudnn' if a.cudnn_sdpa else ''}: "
          f"{np.median(ts):.1f} ms (median of {a.iters}), peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params", flush=True)


if __name__ == "__main__":
    main()
