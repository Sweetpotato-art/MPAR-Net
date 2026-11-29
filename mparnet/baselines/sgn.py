"""Shin et al., AAAI 2019, arXiv:1811.06692 Appendix A and Eq. 3--6.

Two independent networks per appliance; no shared encoder, standalone raw-power
loss, hard gate, standby scalar, or final regression ReLU. Padding is unspecified
in the paper: this implementation explicitly uses valid convolutions.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SGNConfig:
    input_length: int
    output_length: int

    def __post_init__(self):
        if self.input_length <= 33 or not 0 < self.output_length <= self.input_length:
            raise ValueError('SGN requires input >33 and output within input')
        if (self.input_length-self.output_length) % 2:
            raise ValueError('Supervised center must have integer symmetric margins')


class Subnetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers = []
        incoming = 1
        for channels, kernel in zip((30, 30, 40, 50, 50, 50), (10, 8, 6, 5, 5, 5)):
            layers.extend([nn.Conv1d(incoming, channels, kernel), nn.ReLU()])
            incoming = channels
        self.features = nn.Sequential(*layers)
        # Six valid convolutions reduce time length by 9+7+5+4+4+4=33.
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(50*(cfg.input_length-33), 1024),
                                  nn.ReLU(), nn.Linear(1024, cfg.output_length))
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.head(self.features(x.transpose(1, 2))).unsqueeze(-1)


class SGNConv(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.regression = Subnetwork(cfg)
        self.classification = Subnetwork(cfg)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.cfg.input_length, 1):
            raise ValueError('Expected [batch, input_length, 1] aggregate power')
        regression = self.regression(x)
        logits = self.classification(x)
        state = logits.sigmoid()
        return {'power': regression*state, 'regression': regression,
                'state': state, 'state_logits': logits}


def objective(output, target, mask):
    """Gated power MSE + on/off BCE; BCEWithLogits is the stable equivalent."""
    if target.shape != output['power'].shape or mask.shape != target.shape:
        raise ValueError('Target/mask/output must be [batch, output_length, 1]')
    mask = mask.to(target.dtype)
    count = mask.sum().clamp_min(1)
    mse = ((output['power']-target).square()*mask).sum()/count
    bce = (F.binary_cross_entropy_with_logits(output['state_logits'],
            (target > 15/612).to(target.dtype), reduction='none')*mask).sum()/count
    return mse+bce
