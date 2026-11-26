"""Mixture-of-Laplace loss (SEA-RAFT; FreeFlow's bounded variant): a component with b = 1 and one with log b in [0, 10],
mixed by predicted weights. forward(pred [B, K, 1, H, W], gt [B, K, 1, H, W], valid [B, K, H, W], mol [B, K, 3, H, W]):
mol channels = 2 mixture logits + raw log b of the large component."""
import math

import torch
from torch import nn


class MixLaplacianLoss(nn.Module):
    conf_channels = 3

    def __init__(self, max_flow=5000.0, var_max=10.0):
        super().__init__()
        self.max_flow, self.var_max = max_flow, var_max

    def forward(self, predictions, gt, valids, conf):

        nf_losses = []
        for k in range(gt.shape[1]):
            raw_b = conf[:, k, 2:]
            weight = conf[:, k, :2]
            log_b = torch.zeros_like(weight)
            log_b[:, 0] = torch.clamp(raw_b[:, 0], min=0, max=self.var_max)   # large component
            log_b[:, 1] = torch.zeros_like(log_b[:, 0])                       # small, b = 1
            term2 = (gt[:, k] - predictions[:, k]).abs().unsqueeze(2) * torch.exp(-log_b).unsqueeze(1)
            term1 = weight - math.log(2) - log_b
            nf_losses.append(torch.logsumexp(weight, dim=1, keepdim=True)
                             - torch.logsumexp(term1.unsqueeze(1) - term2, dim=2))

        mag = torch.sum(gt ** 2, dim=2).sqrt()
        valid = (valids >= 0.5) & (mag < self.max_flow)
        loss_i = torch.stack(nf_losses, dim=1)
        mask = ~torch.isnan(loss_i.detach()) & ~torch.isinf(loss_i.detach()) & valid[:, :, None]
        if mask.sum() > 0.5:
            return (mask * loss_i).sum() / mask.sum()
        return (0.0 * loss_i).sum().nan_to_num(0.0)
