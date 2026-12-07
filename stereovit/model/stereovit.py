"""StereoViT: a Depth Anything V2 ViT encoder shared by both views, a cross-view transformer decoder, and a disparity head.

Input: a rectified pair, ImageNet-normalised, [B, 3, H, W] each. Output: disparity (positive, px) at the input resolution,
plus the 3 mixture-of-Laplace channels used by the training loss.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import StereoDecoder
from .dinov2 import DINOv2

VIT = {"vitb": dict(depth=12, dim=768, layers=[2, 5, 8, 11]), "vitl": dict(depth=24, dim=1024, layers=[4, 11, 17, 23])}


def upsample_pos_embed(pe, n):
    """[1, 1 + g*g, D] (class token first) -> [1, 1 + n*n, D], bicubic on the g x g patch grid."""
    if pe.shape[1] - 1 == n * n:
        return pe
    g = int(round((pe.shape[1] - 1) ** 0.5))
    grid = pe[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=(n, n), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, n * n, -1)
    return torch.cat([pe[:, :1].float(), grid], dim=1).to(pe.dtype)


class Encoder(nn.Module):
    """Depth Anything V2 ViT (patch 14, fine-tuned). [B, 3, H, W] -> 4 tapped layers concatenated, [B, H/14, W/14, 4 * dim]."""

    def __init__(self, arch, pos_grid=148, layers=None):
        super().__init__()
        self.vit = DINOv2(arch)
        self.idx = list(layers or VIT[arch]["layers"])
        if pos_grid:   # learned positional grid enlarged from DINOv2's 37 x 37 (needed for ~1k x 2k inputs)
            self.vit.pos_embed = nn.Parameter(upsample_pos_embed(self.vit.pos_embed.data, int(pos_grid)))

    def forward(self, x):
        f = self.vit.get_intermediate_layers(x, self.idx, reshape=True)
        return torch.cat(f, dim=1).permute(0, 2, 3, 1)


class DisparityHead(nn.Module):
    """Per decoder token: softmax over `bins` disparities 0, bin_px, ..., (bins - 1) * bin_px and its expectation; then
    convex upsampling (RAFT) by the patch size with 9 weights per pixel from a transposed conv, which also gives 3 MoL
    channels for the loss."""

    def __init__(self, dim, patch=14, bins=128, bin_px=8.0, prior_px=120.0, mol_channels=3):
        super().__init__()
        self.patch, self.bin_px = patch, bin_px
        self.main_path = nn.Sequential(
            nn.Conv2d(dim, 4 * dim, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(4 * dim, 4096, kernel_size=1), nn.ReLU(),
            nn.ConvTranspose2d(4096, 9 + mol_channels, kernel_size=patch, stride=patch))
        self.cls = nn.Conv2d(4096, bins, kernel_size=1)
        with torch.no_grad():   # prior: p(d) ~ exp(-d / prior_px) at initialisation
            self.cls.weight.zero_()
            self.cls.bias.copy_(-torch.arange(bins) * bin_px / prior_px)

    def convex_up(self, d, logits):
        B, _, h, w = d.shape
        p = self.patch
        mask = logits.float().view(B, 9, h, p, w, p).permute(0, 1, 3, 5, 2, 4).softmax(1)
        up = F.unfold(d, 3, padding=1).view(B, 9, 1, 1, h, w)
        return (mask * up).sum(1).permute(0, 3, 1, 4, 2).reshape(B, 1, h * p, w * p)

    def forward(self, x):
        h = self.main_path[:-1](x)
        prob = torch.softmax(self.cls(h).float(), dim=1)
        bins = torch.arange(prob.shape[1], device=x.device, dtype=prob.dtype).view(1, -1, 1, 1) * self.bin_px
        d = (prob * bins).sum(1, keepdim=True)            # [B, 1, h, w] token disparity, px
        up = self.main_path[-1](h)
        return self.convex_up(d, up[:, :9]), up[:, 9:].float()


class StereoViT(nn.Module):
    def __init__(self, arch="vitl", dec_dim=512, dec_depth=8, dec_heads=8, pos_grid=148, layers=None, bins=128, bin_px=8.0,
                 prior_px=120.0, windows=(4, 4), down_ratio=2, train_shape=(952, 1680)):
        super().__init__()
        self.config = dict(arch=arch, dec_dim=dec_dim, dec_depth=dec_depth, dec_heads=dec_heads, pos_grid=pos_grid,
                           layers=list(layers or VIT[arch]["layers"]), bins=bins, bin_px=bin_px, prior_px=prior_px,
                           windows=list(windows), down_ratio=down_ratio, train_shape=list(train_shape))
        self.encoder = Encoder(arch, pos_grid, layers)
        self.decoder = StereoDecoder(4 * VIT[arch]["dim"], dec_dim, dec_depth, dec_heads, tuple(windows), down_ratio)
        self.head = DisparityHead(dec_dim, 14, bins, bin_px, prior_px)
        self.pad_multiple = 14 * math.lcm(windows[0], windows[1], down_ratio)   # 56: a 4 x 4 window grid and 2x pooling of 14 px tokens

    def forward(self, left, right):
        """left, right: [B, 3, H, W] ImageNet-normalised -> {"disp": [B, 1, H, W] (px, >= 0 up to noise), "mol": [B, 3, H, W]}."""
        H, W = left.shape[-2:]
        m = self.pad_multiple
        ph, pw = (m - H % m) % m, (m - W % m) % m
        pad = [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]
        if ph or pw:
            left, right = F.pad(left, pad, mode="replicate"), F.pad(right, pad, mode="replicate")
        f = self.encoder(torch.cat([left, right], dim=0))
        f1, f2 = f.chunk(2, dim=0)
        B, h, w, _ = f1.shape
        y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
        pos = torch.stack([y, x], dim=-1).expand(B, h, w, 2)
        out = self.decoder(f1, f2, pos)
        disp, mol = self.head(out.permute(0, 3, 1, 2).contiguous())
        if ph or pw:
            disp = disp[..., pad[2]:disp.shape[-2] - pad[3], pad[0]:disp.shape[-1] - pad[1]]
            mol = mol[..., pad[2]:mol.shape[-2] - pad[3], pad[0]:mol.shape[-1] - pad[1]]
        return {"disp": disp, "mol": mol}

    # ---- convenience (inference) ----
    @classmethod
    def from_pretrained(cls, name_or_path="stereovit-l", device=None, dtype=None, compile=False):
        """Released weights ('stereovit-m', 'stereovit-l', 'stereovit-l-bench', downloaded from the Hugging Face Hub) or a
        local weights directory -> model in eval mode. Same as stereovit.load."""
        from ..inference import load
        return load(name_or_path, device=device, dtype=dtype, compile=compile)


    def infer(self, left, right, size="train", gray=False):
        """Rectified pair (uint8 RGB H x W x 3, or [B, 3, H, W] in [0, 255]) -> disparity (px), see stereovit.infer."""
        from ..inference import infer
        return infer(self, left, right, size, gray)

    def compile_forward(self, cudagraphs=True):
        """torch.compile the disparity path (fused kernels). cudagraphs=True ("reduce-overhead"): at a fixed input shape the
        whole forward is replayed as one CUDA graph; a new input shape or batch size compiles and captures again."""
        p = next(self.parameters())   # RoPE tables are created here, eagerly, so the compiled graph only reads them
        rope = self.decoder.dec_blocks[0].block1.attn.rope
        rope.inv_freq(self.config["dec_dim"] // self.config["dec_heads"] // 4, p.device)

        def disp_only(left, right):
            return self(left, right)["disp"]
        self._compiled = torch.compile(disp_only, mode="reduce-overhead" if cudagraphs else "default", fullgraph=False, dynamic=False)
        return self

    def forward_compiled(self, left, right):
        out = self._compiled(left, right)
        return out.clone()   # the CUDA-graph output buffer is overwritten by the next call
