"""Benchmark submission files (KITTI 2012 / 2015, ETH3D two-view, Middlebury v3, Spring), as for the reported leaderboard
results (stereovit-l-bench).

    python scripts/submission.py --model stereovit-l-bench --bench eth3d,kitti2012,kitti2015,middlebury,spring --out submissions
    python scripts/submission.py --model stereovit-l-bench --bench kitti2015 --limit 3 --out tmp     # quick format check

Every pair runs at the model's training shape; the disparity is mapped back to the input resolution. Runtime = network +
resize, CUDA-synchronised, no file I/O.

Output layout (what each server expects):
  kitti2015 / kitti2012  <out>/<bench>/disp_0/000000_10.png         16-bit png, disparity * 256 (0 = invalid)
                         kitti2015: zip the disp_0/ folder (cd <out>/kitti2015 && zip -r k15.zip disp_0)
                         kitti2012: zip the pngs at the archive root, no folder (cd <out>/kitti2012/disp_0 && zip k12.zip *.png)
  eth3d                  <out>/eth3d/low_res_two_view/<scene>.pfm   + <scene>.txt "runtime <s>" (20 test + 27 training scenes);
                         zip low_res_two_view/ only
  middlebury             <out>/middlebury/MiddEval3/{training,test}<RES>/<scene>/disp0<NAME>.pfm + time<NAME>.txt (seconds)
  spring                 <out>/spring/<seq>/disp1_{left,right}/disp1_{left,right}_####.dsp5  (HDF5 "disparity", full-HD,
                         positive); the server scores both views, the right one predicted on the horizontally flipped pair
                         (flip(R) as left, flip(L) as right, flipped back); then run Spring's disp1_subsampling tool on
                         <out>/spring to make the upload file
"""
import argparse, glob, os, time

import numpy as np
import torch
from PIL import Image

import stereovit

DATA = "datasets"


def write_pfm(path, disp):
    """Float PFM (little-endian, bottom-to-top rows), the format ETH3D and Middlebury read."""
    disp = np.ascontiguousarray(np.flipud(disp.astype(np.float32)))
    with open(path, "wb") as f:
        f.write(f"Pf\n{disp.shape[1]} {disp.shape[0]}\n-1\n".encode())
        f.write(disp.tobytes())


def pairs(bench, res):
    """[(left path, right path, output key)] for the test split (+ Middlebury training, which the server also scores)."""
    if bench in ("kitti2015", "kitti2012"):
        d = f"{DATA}/KITTI/{bench[5:]}/testing"
        l, r = ("image_2", "image_3") if bench == "kitti2015" else ("colored_0", "colored_1")
        return [(p, p.replace(f"/{l}/", f"/{r}/"), os.path.basename(p)) for p in sorted(glob.glob(f"{d}/{l}/*_10.png"))]
    if bench == "eth3d":
        return [(f"{s}/im0.png", f"{s}/im1.png", os.path.basename(s))   # test + training, as the server scores both
                for split in ("test", "training") for s in sorted(glob.glob(f"{DATA}/ETH3D/two_view_{split}/*"))]
    if bench == "middlebury":
        out = []
        for split in ("training", "test"):
            for s in sorted(glob.glob(f"{DATA}/Middlebury/MiddEval3/{split}{res}/*/")):
                s = s.rstrip("/"); out.append((f"{s}/im0.png", f"{s}/im1.png", f"{split}{res}/{os.path.basename(s)}"))
        return out
    if bench == "spring":
        return [(p, p.replace("frame_left", "frame_right"), p) for p in sorted(glob.glob(f"{DATA}/spring/test/*/frame_left/*.png"))]
    raise ValueError(bench)


def save(bench, out, key, disp, sec, name):
    if bench in ("kitti2015", "kitti2012"):
        os.makedirs(f"{out}/disp_0", exist_ok=True)
        Image.fromarray(np.clip(disp * 256.0 + 0.5, 0, 65535).astype(np.uint16)).save(f"{out}/disp_0/{key}")
    elif bench == "eth3d":
        d = f"{out}/low_res_two_view"; os.makedirs(d, exist_ok=True)
        write_pfm(f"{d}/{key}.pfm", disp)
        open(f"{d}/{key}.txt", "w").write(f"runtime {sec:.4f}\n")
    elif bench == "middlebury":
        d = f"{out}/MiddEval3/{key}"; os.makedirs(d, exist_ok=True)
        write_pfm(f"{d}/disp0{name}.pfm", disp)
        open(f"{d}/time{name}.txt", "w").write(f"{sec:.4f}\n")
    elif bench == "spring":
        import h5py
        cam = "right" if "/frame_right/" in key else "left"
        seq, fn = key.split("/")[-3], os.path.basename(key).replace(f"frame_{cam}", f"disp1_{cam}").replace(".png", ".dsp5")
        d = f"{out}/{seq}/disp1_{cam}"; os.makedirs(d, exist_ok=True)
        with h5py.File(f"{d}/{fn}", "w") as f:
            f.create_dataset("disparity", data=disp.astype(np.float32), compression="gzip", compression_opts=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"one of {stereovit.MODELS} or a local weights directory")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--bench", required=True, help="comma list of kitti2015, kitti2012, eth3d, middlebury, spring")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", default="F", help="Middlebury resolution Q | H | F")
    ap.add_argument("--name", default="StereoViT", help="Middlebury method name in the file names")
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only (format check)")
    ap.add_argument("--fp32", action="store_true", help="float32 instead of bfloat16 (reported results: bfloat16)")
    a = ap.parse_args()
    global DATA
    DATA = a.data_root
    torch.backends.cuda.enable_cudnn_sdp(False)   # as for the reported results
    model = stereovit.load(a.model, dtype=torch.float32 if a.fp32 else torch.bfloat16)
    for bench in a.bench.split(","):
        ps = pairs(bench, a.res)[: a.limit or None]
        out = os.path.join(a.out, bench)
        print(f"[{bench}] {len(ps)} pairs -> {out}", flush=True)
        if ps:   # untimed warm-up (CUDA context, kernel selection) so the first reported runtime is not inflated
            W = np.array(Image.open(ps[0][0]).convert("RGB"))
            for _ in range(3):
                model.infer(W, W)
        for i, (lp, rp, key) in enumerate(ps):
            L = np.array(Image.open(lp).convert("RGB")); R = np.array(Image.open(rp).convert("RGB"))
            torch.cuda.synchronize(); t0 = time.time()
            disp = model.infer(L, R)
            torch.cuda.synchronize(); sec = time.time() - t0
            save(bench, out, key, disp.clamp(min=0).cpu().numpy(), sec, a.name)
            if bench == "spring":   # right-view disparity: mirror the pair so the right image becomes the reference
                Lf, Rf = np.ascontiguousarray(R[:, ::-1]), np.ascontiguousarray(L[:, ::-1])
                disp_r = model.infer(Lf, Rf).flip(-1)
                save(bench, out, rp, disp_r.clamp(min=0).cpu().numpy(), sec, a.name)
            if i % 50 == 0:
                print(f"  {i}/{len(ps)} {key} {L.shape[1]}x{L.shape[0]} {sec:.3f}s", flush=True)


if __name__ == "__main__":
    main()
