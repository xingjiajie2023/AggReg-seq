"""Frozen-feature residual adapter: 256 -> 128 -> 256, LN, project 64, L2."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAdapter(nn.Module):
    def __init__(self, frozen_dim=256, hidden=128, out_dim=64):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(frozen_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, frozen_dim))
        self.norm = nn.LayerNorm(frozen_dim)
        self.proj = nn.Linear(frozen_dim, out_dim)

    def forward(self, feats):
        z = self.norm(feats + self.residual(feats))
        return F.normalize(self.proj(z), dim=-1)
