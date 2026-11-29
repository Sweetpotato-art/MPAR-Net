"""Dataset-independent original MAT-Conv, with a configurable appliance count."""
from types import SimpleNamespace
import torch
from torch import nn
from .mat_reference import ApplSA, ApplFF


class ApplianceBlock(nn.Module):
    def __init__(self, cfg, count, last=False):
        super().__init__()
        self.temporal = nn.ModuleList([ApplSA(cfg) for _ in range(count)])
        self.exchange = nn.MultiheadAttention(2*cfg.hidden, 2, batch_first=True)
        self.norm = nn.LayerNorm(2*cfg.hidden)
        self.regression = nn.ModuleList([ApplFF(cfg) for _ in range(count)])
        self.classification = nn.ModuleList([ApplFF(cfg) for _ in range(count)]) if last else None

    def forward(self, branches):
        features = [layer(x) for layer, x in zip(self.temporal, branches)]
        b, t, c = features[0].shape
        j = len(features)
        combined = torch.stack(features, dim=2).reshape(b*t, j, c)
        # Keep the public MAT attention computation, including returned weights.
        exchanged = self.exchange(combined, combined, combined, need_weights=True)[0].reshape(b, t, j, c)
        updated = [self.norm(exchanged[:, :, k]+x) for k, x in enumerate(features)]
        reg = [layer(x) for layer, x in zip(self.regression, updated)]
        cls = [layer(x) for layer, x in zip(self.classification, updated)] if self.classification is not None else None
        return reg, cls


class OriginalMAT(nn.Module):
    """Public MATconv equations, with appliance count as a parameter.

    Preserve final power = unrestricted regression * sigmoid(state); no new ReLU,
    normalization, attention, background head or power allocation is inserted.
    """
    def __init__(self, appliances=5, hidden=32, dropout=.1):
        super().__init__()
        cfg = SimpleNamespace(hidden=hidden, dropout=dropout)
        self.appliances = appliances
        self.sharedLayer = nn.Sequential(
            nn.Conv1d(1, 30, 10, padding='same'), nn.ReLU(True),
            nn.Conv1d(30, 30, 8, padding='same'), nn.ReLU(True),
            nn.Conv1d(30, 40, 6, padding='same'), nn.ReLU(True),
            nn.Conv1d(40, 50, 5, padding='same'), nn.ReLU(True),
            nn.Conv1d(50, 50, 5, padding='same'), nn.ReLU(True),
            nn.Conv1d(50, 2*hidden, 5, padding='same'), nn.ReLU(True))
        self.blocks = nn.ModuleList([ApplianceBlock(cfg, appliances, last=i == 2) for i in range(3)])
        def head():
            return nn.Sequential(nn.Linear(2*hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.regression_heads = nn.ModuleList([head() for _ in range(appliances)])
        self.state_heads = nn.ModuleList([head() for _ in range(appliances)])

    def forward(self, x):
        shared = self.sharedLayer(x.transpose(1, 2)).transpose(1, 2)
        branches = [shared]*self.appliances
        for block in self.blocks:
            branches, states = block(branches)
        reg = [h(v) for h, v in zip(self.regression_heads, branches)]
        prob = [torch.sigmoid(h(v)) for h, v in zip(self.state_heads, states)]
        # Multiply per branch BEFORE concatenation, matching the upstream graph
        # and its gradient accumulation order, not just the algebraic formula.
        return {'power': torch.cat([r*p for r, p in zip(reg, prob)], -1),
                'state': torch.cat(prob, -1), 'regression': torch.cat(reg, -1)}
