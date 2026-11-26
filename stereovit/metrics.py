"""Disparity metrics 
  epe    per-image mean of |pred-gt| over valid, then averaged over images
  d1     SUM over images of #(|e|>3 AND |e|/gt>0.05), divided by the SUM of
         valid counts, x100                                  <- PIXEL-weighted
  bad t  per-image mean of (|e|>t) over valid, x100, then averaged over images

All inputs are positive disparity.
"""
from collections import OrderedDict

import torch
import torch.distributed as dist


class DispMetrics:
    def __init__(self, thresholds=(0.5, 1.0, 2.0, 3.0), max_disp=None, only_valid=True):
        self.thresholds = tuple(thresholds)
        self.max_disp = float("inf") if max_disp is None else max_disp
        self.only_valid = only_valid
        self.reset()

    def reset(self):
        self._epe = []                                   # per-image means
        self._bad = {t: [] for t in self.thresholds}     # per-image means
        self._d1_count = 0.0                             # pixel counts
        self._valid_count = 0.0
        self._const_baseline = []                        # per-image, for the collapse check

    @torch.no_grad()
    def update(self, disp_pred, disp_gt, valid_gt):
        """All positive disparity. Shapes [B,H,W] or broadcastable to it."""
        disp_pred = disp_pred.reshape(disp_pred.shape[0], -1).float()
        disp_gt = disp_gt.reshape(disp_gt.shape[0], -1).float()
        valid_gt = valid_gt.reshape(valid_gt.shape[0], -1)
        valid = (valid_gt >= 0.5) if self.only_valid else torch.ones_like(valid_gt, dtype=torch.bool)
        valid = valid & (disp_gt < self.max_disp) & torch.isfinite(disp_gt)

        for i in range(disp_gt.shape[0]):
            v = valid[i]
            if v.sum() == 0:
                continue
            e = (disp_pred[i] - disp_gt[i]).abs()[v]
            g = disp_gt[i][v]
            if not torch.isfinite(e.mean()):
                continue
            self._epe.append(e.mean().item())
            for t in self.thresholds:
                self._bad[t].append((e > t).float().mean().item())
            self._d1_count += ((e > 3.0) & (e / g.clamp(min=1e-6) > 0.05)).float().sum().item()
            self._valid_count += v.sum().item()
            self._const_baseline.append((g - g.mean()).abs().mean().item())

    def compute(self, distributed=False):
        epe, bad = self._epe, {t: v for t, v in self._bad.items()}
        d1c, vc, base = self._d1_count, self._valid_count, self._const_baseline
        if distributed and dist.is_initialized():
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, (epe, bad, d1c, vc, base))
            epe = [x for g in gathered for x in g[0]]
            bad = {t: [x for g in gathered for x in g[1][t]] for t in self.thresholds}
            d1c = sum(g[2] for g in gathered)
            vc = sum(g[3] for g in gathered)
            base = [x for g in gathered for x in g[4]]
        if not epe:
            return {}
        # float32 accumulation, exactly as WAFT does it (torch.tensor(list).mean()),
        # so the two agree bit-for-bit rather than to 1e-6.
        out = OrderedDict()
        out["epe"] = torch.tensor(epe).mean().item()                  # per-image mean
        out["d1"] = torch.tensor(d1c).sum().item() / torch.tensor(vc).sum().item() * 100
        for t in self.thresholds:
            out[f"bad{t}"] = torch.tensor(bad[t]).mean().item() * 100  # per-image mean
        out["epe_const_baseline"] = torch.tensor(base).mean().item()
        out["n_images"] = float(len(epe))
        out["n_valid_px"] = float(vc)
        return out
