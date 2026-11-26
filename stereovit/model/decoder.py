"""Cross-view decoder (FreeFlow / CroCo binocular decoder) with row cross-attention in its global pass.

Each decoder block updates the left-view tokens only, in three passes:
  1. window:          4 x 4 grid of windows, self-attention + cross-attention to the right view's same window,
  2. shifted window:  the same on windows shifted by half a window,
  3. global:          on a 2x-downsampled grid, self-attention over all tokens + cross-attention to the right-view
                      tokens of the same row (a rectified pair matches along rows),
followed by a residual LayerNorm. Positions enter through 2D RoPE; attention temperature is scale * log(N).
"""
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

LayerNorm = partial(nn.LayerNorm, eps=1e-6)


class RoPE2D(nn.Module):
    """2D rotary position embedding (CroCo). Per head, channels [0, D/4) and [D/4, D/2) rotate as pairs with the row index,
    [D/2, 3D/4) and [3D/4, D) with the column index, at frequencies base^(-i / (D/4)). Computed in float32 and rounded to the
    token dtype once, as CroCo's CUDA kernel (cuRoPE2D) that produced the released results."""

    def __init__(self, freq=100.0):
        super().__init__()
        self.base = freq
        self.cache = {}

    def inv_freq(self, Q, device):
        if (Q, device) not in self.cache:   # 1 / base^(i / Q), float32 on the device (as the kernel's powf)
            self.cache[Q, device] = 1.0 / torch.pow(torch.tensor(self.base, dtype=torch.float32, device=device),
                                                     torch.arange(Q, device=device, dtype=torch.float32) / Q)
        return self.cache[Q, device]

    def forward(self, tokens, positions):
        """tokens [B, heads, N, D], positions [B, N, 2] (row, col) -> tokens [B, heads, N, D]."""
        Q = tokens.shape[-1] // 4
        inv = self.inv_freq(Q, tokens.device)
        pos = positions[:, None, :, :].float()                          # [B, 1, N, 2]
        out = []
        for axis, (u, v) in enumerate(((0, 1), (2, 3))):
            ang = pos[..., axis:axis + 1] * inv                           # [B, 1, N, Q]
            c, s = ang.cos(), ang.sin()
            tu, tv = tokens[..., u * Q:(u + 1) * Q].float(), tokens[..., v * Q:(v + 1) * Q].float()
            out += [tu * c - tv * s, tv * c + tu * s]
        return torch.cat(out, dim=-1).to(tokens.dtype)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, rope):
        super().__init__()
        self.num_heads, self.scale, self.rope = num_heads, (dim // num_heads) ** -0.5, rope
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, pos):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).transpose(1, 3)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, k = self.rope(q, pos), self.rope(k, pos)
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale * math.log(N))
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class CrossAttention(nn.Module):
    """Queries from the left view, keys / values from the right view. row_hw=(h, w): both are an h x w grid and each
    query attends only to the keys of its own row; the temperature still uses the full token count."""

    def __init__(self, dim, num_heads, rope):
        super().__init__()
        self.num_heads, self.scale, self.rope = num_heads, (dim // num_heads) ** -0.5, rope
        self.projq, self.projk, self.projv = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, y, xpos, ypos, row_hw=None):
        B, Nq, C = x.shape
        Nk, nh = y.shape[1], self.num_heads
        q = self.rope(self.projq(x).reshape(B, Nq, nh, -1).permute(0, 2, 1, 3), xpos)
        k = self.rope(self.projk(y).reshape(B, Nk, nh, -1).permute(0, 2, 1, 3), ypos)
        v = self.projv(y).reshape(B, Nk, nh, -1).permute(0, 2, 1, 3)
        scale = self.scale * math.log(Nq)
        if row_hw is not None:   # [B, nh, h*w, d] -> [B*h, nh, w, d]: every row is its own sequence
            h, w = row_hw
            q, k, v = (t.reshape(B, nh, h, w, -1).transpose(1, 2).reshape(B * h, nh, w, -1) for t in (q, k, v))
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
            out = out.reshape(B, h, nh, w, -1).transpose(1, 2).reshape(B, nh, Nq, -1)
        else:
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        return self.proj(out.transpose(1, 2).reshape(B, Nq, C))


class DecoderBlock(nn.Module):
    """Pre-norm transformer block: self-attention, cross-attention to the (normed) right view, MLP."""

    def __init__(self, dim, num_heads, rope, mlp_ratio=4):
        super().__init__()
        self.norm1, self.norm2, self.norm3, self.norm_y = LayerNorm(dim), LayerNorm(dim), LayerNorm(dim), LayerNorm(dim)
        self.attn = SelfAttention(dim, num_heads, rope)
        self.cross_attn = CrossAttention(dim, num_heads, rope)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, y, xpos, ypos, row_hw=None):
        x = x + self.attn(self.norm1(x), xpos)
        y = self.norm_y(y)
        x = x + self.cross_attn(self.norm2(x), y, xpos, ypos, row_hw=row_hw)
        return x + self.mlp(self.norm3(x))


def window_partition(x, window_hw):
    """[B, H, W, C] -> [B * nwin, wh * ww, C] for windows of window_hw tokens."""
    B, H, W, C = x.shape
    wh, ww = window_hw
    x = x.view(B, H // wh, wh, W // ww, ww, C).permute(0, 1, 3, 2, 4, 5)
    return x.contiguous().view(-1, wh * ww, C)


def window_reverse(windows, window_hw, H, W):
    wh, ww = window_hw
    C = windows.shape[-1]
    x = windows.view(-1, H // wh, W // ww, wh, ww, C).permute(0, 1, 3, 2, 4, 5)
    return x.contiguous().view(-1, H, W, C)


class StereoDecoderBlock(nn.Module):
    """Window, shifted-window and global (row cross-attention) passes on the left-view tokens [B, H, W, C]."""

    def __init__(self, dim, num_heads, rope, windows=(4, 4), down_ratio=2):
        super().__init__()
        self.windows, self.down_ratio = windows, down_ratio
        self.block1 = DecoderBlock(dim, num_heads, rope)
        self.block2 = DecoderBlock(dim, num_heads, rope)
        self.block_global = DecoderBlock(dim, num_heads, rope)
        self.feat_down = nn.Conv2d(dim, dim, kernel_size=down_ratio, stride=down_ratio)
        self.feat_up = nn.ConvTranspose2d(dim, dim, kernel_size=down_ratio, stride=down_ratio)
        self.global_norm = LayerNorm(dim)

    def forward(self, x, xpos, right):
        B, H, W, C = x.shape
        win = (H // self.windows[0], W // self.windows[1])
        shift = (-(win[0] // 2), -(win[1] // 2))
        # 1. windows
        out = self.block1(window_partition(x, win), right["win"], window_partition(xpos, win), right["win_pos"])
        x = window_reverse(out, win, H, W)
        # 2. shifted windows
        out = self.block2(window_partition(torch.roll(x, shift, (1, 2)), win), right["swin"],
                          window_partition(torch.roll(xpos, shift, (1, 2)), win), right["swin_pos"])
        x = torch.roll(window_reverse(out, win, H, W), (-shift[0], -shift[1]), (1, 2))
        # 3. global pass on the 2x-downsampled grid, row cross-attention
        r = self.down_ratio
        h, w = H // r, W // r
        xg = self.feat_down(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(B, h * w, C)
        out = self.block_global(xg, right["global"], xpos[:, :h, :w].reshape(B, h * w, 2), right["global_pos"], row_hw=(h, w))
        out = self.feat_up(out.view(B, h, w, C).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.global_norm(x + out)


class StereoDecoder(nn.Module):
    """Left / right encoder tokens [B, H, W, C_enc] -> decoded left tokens [B, H, W, dim]."""

    def __init__(self, in_dim, dim, depth, num_heads, windows=(4, 4), down_ratio=2, rope_freq=100.0):
        super().__init__()
        self.windows, self.down_ratio = windows, down_ratio
        rope = RoPE2D(rope_freq)
        self.decoder_embed = nn.Linear(in_dim, dim)
        self.decoder_feat_down = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=down_ratio, stride=down_ratio))
        self.dec_blocks = nn.ModuleList([StereoDecoderBlock(dim, num_heads, rope, windows, down_ratio) for _ in range(depth)])
        self.dec_norm = LayerNorm(dim)
        self.grad_ckpt = False   # activation checkpointing (training only)

    def forward(self, f1, f2, pos):
        x, y = self.decoder_embed(f1), self.decoder_embed(f2)
        B, H, W, C = x.shape
        win = (H // self.windows[0], W // self.windows[1])
        shift = (-(win[0] // 2), -(win[1] // 2))
        r = self.down_ratio
        right = {   # the right view is not updated: its window / shifted / global inputs are computed once
            "win": window_partition(y, win), "win_pos": window_partition(pos, win),
            "swin": window_partition(torch.roll(y, shift, (1, 2)), win), "swin_pos": window_partition(torch.roll(pos, shift, (1, 2)), win),
            "global": self.decoder_feat_down(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(B, H * W // r ** 2, C),
            "global_pos": pos[:, :H // r, :W // r].reshape(B, H * W // r ** 2, 2),
        }
        ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.dec_blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, pos, right, use_reentrant=False) if ckpt else blk(x, pos, right)
        return self.dec_norm(x)
