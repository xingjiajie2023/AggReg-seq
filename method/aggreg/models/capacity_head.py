"""Capacity head: bounded log-space residual on a library-size proxy.

n0_j = (L_j^B + d) / (mean L^A + d)
n_hat_j = (n0_j + d) * exp(2 * tanh(f_theta(j) / 2))
Final layer zero-initialized: initial prediction equals the proxy.
Inputs are observation-only (frozen features, UMI stats, detected fraction).
"""
import torch
import torch.nn as nn


class CapacityHead(nn.Module):
    def __init__(self, feat_dim=64, comp_stats=8, hidden=64, delta=1.0):
        super().__init__()
        self.delta = delta
        in_dim = feat_dim + 3 + comp_stats   # feats, log1p L, det_frac, log(mean L_A)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def composition_stats(counts, k=8):
        """Observed gene-composition summary: top-k bin fractions by library."""
        lib = counts.sum(dim=1, keepdim=True).clamp_min(1e-9)
        p = counts / lib
        vals, _ = torch.topk(p, k, dim=1)
        return vals

    def forward(self, zb, target_counts, source_counts):
        lib = target_counts.sum(dim=1)
        lib_a = source_counts.sum(dim=1).mean()
        d = self.delta
        n0 = (lib + d) / (lib_a + d)
        feats = [zb,
                 torch.log1p(lib)[:, None],
                 (target_counts > 0).float().mean(dim=1)[:, None],
                 torch.log1p(lib_a).repeat(len(lib))[:, None],
                 self.composition_stats(target_counts)]
        x = torch.cat(feats, dim=1)
        corr = 2.0 * torch.tanh(self.net(x)[:, 0] / 2.0)
        return (n0 + d) * torch.exp(corr)
