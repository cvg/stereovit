"""Zero-shot evaluation on the training splits of ETH3D, Middlebury and KITTI (all pixels; --noc: non-occluded).

    python scripts/evaluate.py --model stereovit-l --datasets eth3d middlebury_Q kitti2012 kitti2015
    python scripts/evaluate.py --model path/to/weights_dir --fp32 --compile --out results.json

Metrics (WAFT-Stereo's aggregation): EPE and BP-x are per-image means; D1 (|e| > 3 px and > 5 %) is pixel-weighted.
"""
import argparse
import json
import time

import torch

import stereovit
from stereovit.data.eval_sets import THRESH, build
from stereovit.metrics import DispMetrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stereovit-l", help=f"one of {stereovit.MODELS} or a local weights directory")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--datasets", nargs="+", default=["eth3d", "middlebury_Q", "kitti2012", "kitti2015"])
    ap.add_argument("--noc", action="store_true", help="non-occluded pixels only")
    ap.add_argument("--size", default="train", help="'train' (default, as reported), 'native', or HxW")
    ap.add_argument("--fp32", action="store_true", help="run in float32 instead of bfloat16")
    ap.add_argument("--compile", action="store_true", help="torch.compile + CUDA graphs")
    ap.add_argument("--cudnn_sdpa", action="store_true", help="allow PyTorch's cuDNN attention kernel (off for the reported numbers)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    size = a.size if a.size in ("train", "native") else tuple(int(v) for v in a.size.split("x"))

    if a.compile and a.size == "native":
        print("warning: --compile with --size native compiles and captures a new CUDA graph for every image size", flush=True)
    torch.backends.cuda.enable_cudnn_sdp(a.cudnn_sdpa)
    torch.backends.cuda.matmul.allow_tf32 = True   # only affects --fp32
    model = stereovit.load(a.model, dtype=torch.float32 if a.fp32 else torch.bfloat16, compile=a.compile)
    results = {}
    for name in a.datasets:
        ds = build(name, a.data_root, a.noc)
        met = DispMetrics(thresholds=(THRESH[name],))
        t0 = time.time()
        for i in range(min(len(ds), a.limit or len(ds))):
            s = ds[i]
            d = model.infer(s["img1"], s["img2"], size=size).cpu()
            met.update(d[None], torch.from_numpy(s["disp"])[None], torch.from_numpy(s["valid"])[None])
        r = met.compute()
        results[name] = {k: r[k] for k in ("epe", "d1", f"bad{THRESH[name]}", "n_images")}
        head = "D1" if name.startswith("kitti") else f"BP-{THRESH[name]:g}"
        val = r["d1"] if name.startswith("kitti") else r[f"bad{THRESH[name]}"]
        print(f"{name:14s} {head} {val:6.2f}   EPE {r['epe']:.3f}   ({int(r['n_images'])} images, {time.time() - t0:.0f} s)", flush=True)
    if a.out:
        json.dump({"model": a.model, "noc": a.noc, "size": a.size, "fp32": a.fp32, "compile": a.compile, "cudnn_sdpa": a.cudnn_sdpa, "results": results},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
