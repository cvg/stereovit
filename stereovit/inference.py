"""Loading released weights and running a rectified stereo pair.

    import stereovit
    model = stereovit.load("stereovit-l")        # CUDA + bfloat16 if a GPU is available, else CPU + float32
    disp = model.infer(left, right)                                  # H x W disparity (px), float32 torch tensor

`left` / `right`: uint8 RGB numpy arrays or tensors (H x W x 3), or float tensors [3, H, W] / [B, 3, H, W] in [0, 255].
Every pair is resized to the model's training shape (952 x 1680, or 1456 x 2520 for stereovit-l-bench), as for all
reported results; the disparity is resized back to the input size and scaled by the width ratio.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .model.stereovit import StereoViT

HF_REPO = "Kristen-Z/StereoViT"
MODELS = ("stereovit-m", "stereovit-l", "stereovit-l-bench")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)   # ITU-R BT.601, as cv2 / PIL grayscale


def _files(name_or_path):
    """A model name (downloaded from the Hugging Face Hub) or a local directory -> (config.json, model.safetensors)."""
    if os.path.isdir(name_or_path):
        d = name_or_path
        return os.path.join(d, "config.json"), os.path.join(d, "model.safetensors")
    if name_or_path not in MODELS:
        raise ValueError(f"unknown model {name_or_path!r}; choose from {MODELS} or pass a directory")
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download(HF_REPO, f"{name_or_path}/{f}")
    return get("config.json"), get("model.safetensors")


def load(name_or_path="stereovit-l", device=None, dtype=None, compile=False):
    """Released StereoViT weights -> model in eval mode. dtype: torch.bfloat16 (default; all reported results) or
    torch.float32; the whole network runs in that dtype. compile=True: torch.compile with CUDA graphs (fixed input
    shape; the first call compiles, ~1 min)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:   # bfloat16 on GPU (all reported results), float32 on CPU
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    from safetensors.torch import load_file
    cfg_path, w_path = _files(name_or_path)
    with open(cfg_path) as f:
        cfg = json.load(f)
    model = StereoViT(**cfg)
    model.load_state_dict(load_file(w_path), strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    if compile:
        model.compile_forward()
    return model


def _normalised(img, device, gray=False):
    """uint8 / float image(s) in [0, 255] (H x W x 3, 3 x H x W or B x 3 x H x W) -> ImageNet-normalised float32
    [B, 3, H, W] on device (gray: luma repeated to 3 channels first). Numpy input is normalised on the CPU, exactly as for the
    reported results (on the GPU, division by a constant can round the last bit differently, which bfloat16 can amplify)."""
    t = torch.from_numpy(np.ascontiguousarray(img)) if isinstance(img, np.ndarray) else img
    if t.ndim == 3 and t.shape[-1] == 3 and t.shape[0] != 3:
        t = t.permute(2, 0, 1)
    elif t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    if t.ndim == 3:
        t = t[None]
    t = t.float() / 255.0
    if gray:
        t = (t * LUMA.to(t.device)).sum(1, keepdim=True).expand(-1, 3, -1, -1)
    t = (t - MEAN.to(t.device)) / STD.to(t.device)
    return t.to(device)


@torch.inference_mode()
def infer(model, left, right, size="train", gray=False):
    """Rectified pair -> disparity [H, W] (or [B, H, W] for batched input), float32, positive px, left view.
    size: 'train' (the model's training shape; reported results), 'native' (the input size), or (H, W).
    gray: run on grayscale versions of both views; empirically more stable on some real cameras (reported results: colour)."""
    p = next(model.parameters())
    l, r = _normalised(left, p.device, gray), _normalised(right, p.device, gray)
    batched = left.ndim == 4
    h, w = l.shape[-2:]
    H, W = tuple(model.config["train_shape"]) if size == "train" else (h, w) if size == "native" else tuple(size)
    x = torch.cat([l, r])
    if (H, W) != (h, w):
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    x = x.to(p.dtype)
    disp = model.forward_compiled(*x.chunk(2)) if getattr(model, "_compiled", None) else model(*x.chunk(2))["disp"]
    disp = disp.float()
    if (H, W) != (h, w):
        disp = F.interpolate(disp, size=(h, w), mode="bilinear", align_corners=False) * (w / W)
    return disp[:, 0] if batched else disp[0, 0]


def disparity_to_depth(disp, fx, baseline, doffs=0.0):
    """Metric depth (units of `baseline`) from disparity (px): Z = fx * B / (d + doffs); doffs = cx_right - cx_left."""
    d = disp + doffs
    if torch.is_tensor(d):
        return torch.where(d > 0, fx * baseline / d.clamp_min(1e-6), torch.zeros_like(d))
    return np.where(d > 0, fx * baseline / np.maximum(d, 1e-6), 0.0)
