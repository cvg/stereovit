"""StereoViT demo: disparity map and point cloud from a stereo pair.

Inputs: two images of the same size, left view first.
  - A stereo camera pair: the left and right images of one stereo camera, rectified as the camera SDK outputs them.
    Add --fx (px) and --baseline (m) from the calibration for a point cloud in metres.
  - Two photos, e.g. from a phone: take a photo, move the camera 5-10 cm to the right (pointing the same way) and take a
    second one. They are aligned automatically, with the focal length from the photos; add --baseline (how far you moved
    the camera, m) for a point cloud in metres.

    python demo.py left.png right.png                                   # disparity + point cloud up to scale
    python demo.py left.png right.png --fx 1050 --baseline 0.12          # metric point cloud (metres)
    python demo.py photo1.jpg photo2.jpg --baseline 0.08                 # two photos taken 8 cm apart

    # bundled examples, with their camera intrinsics
    python demo.py assets/examples/fence/left.png assets/examples/fence/right.png --fx 520.56 --baseline 0.12 --max_depth 20
    python demo.py assets/examples/kitchen/left.png assets/examples/kitchen/right.png --fx 520.6 --baseline 0.12 --max_depth 3
    python demo.py assets/examples/motorcycle/left.png assets/examples/motorcycle/right.png --fx 995 --baseline 0.193 --doffs 31.1

Outputs in --out (default output/): disp.npy (float32 disparity in px, left view), disp.png (colour), cloud.ply (points
coloured by the left image, in the left camera frame); for aligned photos also the aligned views and their disparity
(left_rectified.png, right_rectified.png, disp_rectified.npy).
"""
import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from stereovit import MODELS, disparity_to_depth, load
from stereovit.rectify import check_pair, focal_from_exif, rectified_depth, rectified_points, rectify_uncalibrated, to_original


def read_image(path):
    """RGB uint8 image, rotated upright as the EXIF orientation says (phone photos), and its EXIF focal length (px) or None."""
    img = Image.open(path)
    return np.array(ImageOps.exif_transpose(img).convert("RGB")), focal_from_exif(img)


def write_ply(path, pts, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = pts, rgb
        f.write(rec.tobytes())


def colorize(disp):
    from matplotlib import colormaps
    lo, hi = np.percentile(disp, [1, 99])
    return (colormaps["turbo"](np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8)


def clean_mask(Z, keep, max_depth=None):
    """Valid points: drop far points (beyond max_depth, or the farthest 2 % if the scale is unknown) and "flying pixels"
    across depth edges (3 x 3 depth range > 5 %)."""
    if max_depth:
        keep &= Z < max_depth
    elif keep.any():
        keep &= Z <= np.percentile(Z[keep], 98)
    Zf = np.where(keep, Z, 0).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    keep &= (cv2.dilate(Zf, k) - cv2.erode(Zf, k)) < 0.05 * np.maximum(Z, 1e-6)
    if keep.sum() > 4e6:   # at most ~4 M points
        step = int(np.ceil(np.sqrt(keep.sum() / 4e6)))
        sub = np.zeros_like(keep); sub[::step, ::step] = True; keep &= sub
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("left", nargs="?", help="left image")
    ap.add_argument("right", nargs="?", help="right image")
    ap.add_argument("--model", default="stereovit-l", help=f"one of {MODELS} or a local weights directory")
    ap.add_argument("--out", default="output")
    ap.add_argument("--no_check", action="store_true", help="trust the pair: no order / rectification check")
    ap.add_argument("--fx", type=float, default=None, help="focal length (px); for photos it is read from the files")
    ap.add_argument("--baseline", type=float, default=None, help="distance between the two cameras (m), or how far you moved the camera")
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--doffs", type=float, default=0.0, help="cx_right - cx_left (px), e.g. Middlebury")
    ap.add_argument("--max_depth", type=float, default=None, help="drop points farther than this (m)")
    ap.add_argument("--gray", action="store_true", help="run on grayscale versions of both images (more stable on some cameras)")
    a = ap.parse_args(argv)
    if not (a.left and a.right):
        ap.error("give the left and right image paths")

    for p in (a.left, a.right):
        if not os.path.isfile(p):
            raise SystemExit(f"no such image: {p}")
    (left, f_left), (right, f_right) = read_image(a.left), read_image(a.right)
    if left.shape != right.shape:
        print(f"left {left.shape[1]}x{left.shape[0]} and right {right.shape[1]}x{right.shape[0]} differ in size: resizing the right one")
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)
    os.makedirs(a.out, exist_ok=True)
    cuda = torch.cuda.is_available()
    model = load(a.model, device="cuda" if cuda else "cpu", dtype=torch.bfloat16 if cuda else torch.float32)
    H = None
    if not a.no_check:
        c = check_pair(left, right)
        if "median_abs_dy" not in c:
            print(f"could not check the pair ({c['warnings'][0]}); assuming it is rectified")
        elif c["median_abs_dx"] < 0.5 and c["median_abs_dy"] < 0.5:
            print("WARNING: the two images are (nearly) identical: no stereo baseline, the disparity is meaningless")
        else:
            if c["neg_disparity"] > 0.5:
                print(f"left / right look swapped ({100 * c['neg_disparity']:.0f} % negative disparities): swapping them")
                left, right = right, left
                c = check_pair(left, right)
            if c.get("median_abs_dy", 0.0) > c.get("max_dy", float("inf")):
                print(f"not rectified (matches {c['median_abs_dy']:.1f} px apart vertically): rectifying without calibration")
                focal = a.fx or f_left or f_right
                try:
                    L, R, H, info = rectify_uncalibrated(left, right, focal=focal)
                except RuntimeError as e:
                    raise SystemExit(f"could not rectify the pair: {e}. Or rectify it with the camera calibration, or pass "
                                     "--no_check to run on it as is")
                src = "given" if a.fx else "from EXIF" if focal else "estimated; give --fx for an accurate 3-D shape"
                print(f"  {info['median_abs_dy_after']:.2f} px vertical offset after rectification, focal length "
                      f"{info['focal']:.0f} px ({src})")
                Image.fromarray(L).save(os.path.join(a.out, "left_rectified.png"))
                Image.fromarray(R).save(os.path.join(a.out, "right_rectified.png"))
            else:
                print(f"pair is rectified (median vertical offset {c.get('median_abs_dy', float('nan')):.2f} px)")
    if H is None:
        disp = model.infer(left, right, gray=a.gray).cpu().numpy()
    else:
        disp_rect = model.infer(L, R, gray=a.gray).cpu().numpy()
        np.save(os.path.join(a.out, "disp_rectified.npy"), disp_rect)
        disp = to_original(disp_rect, H, left.shape)

    np.save(os.path.join(a.out, "disp.npy"), disp)
    Image.fromarray(colorize(disp)).save(os.path.join(a.out, "disp.png"))
    print(f"disparity {disp.shape[1]}x{disp.shape[0]}, {disp.min():.1f}-{disp.max():.1f} px -> {a.out}/disp.png, disp.npy")

    # point cloud in the left camera frame (x right, y down, z forward)
    if H is None:   # rectified input: metric with the camera's fx / baseline, otherwise up to scale (guessed focal length)
        metric = bool(a.fx and a.baseline)
        Hc, Wc = disp.shape
        fx = a.fx if metric else float(max(Hc, Wc))
        cx = a.cx if (metric and a.cx is not None) else Wc / 2
        cy = a.cy if (metric and a.cy is not None) else Hc / 2
        Z = disparity_to_depth(disp, fx, a.baseline if metric else 1.0, a.doffs if metric else 0.0)
        keep = clean_mask(Z, (disp > 0.5) & (Z > 0), a.max_depth if metric else None)
        v, u = np.nonzero(keep)
        pts = np.stack([(u - cx) * Z[v, u] / fx, (v - cy) * Z[v, u] / fx, Z[v, u]], -1)
        rgb = left[keep]
        kind = "metric (m)" if metric else "up to scale (add --fx and --baseline for metres)"
    else:           # auto-rectified: scale from --baseline (how far the camera moved) if given, else up to scale
        metric = bool(a.baseline)
        Z = rectified_depth(disp_rect, info, a.baseline or 1.0)
        keep = clean_mask(Z, (disp_rect > 0.5) & (Z > 0) & info["inside"], a.max_depth if metric else None)
        pts, rgb = rectified_points(Z, info, keep), L[keep]
        kind = "metric (m), scale from --baseline" if metric else "up to scale (add --baseline for metres)"
    write_ply(os.path.join(a.out, "cloud.ply"), pts.astype(np.float32), rgb)
    print(f"point cloud: {len(pts):,} points, {kind} -> {a.out}/cloud.ply")


if __name__ == "__main__":
    main()
