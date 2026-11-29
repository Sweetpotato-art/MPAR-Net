"""Multiscale power, state and interval-specific background objectives."""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LossConfig:
    background: float = 1.0
    state: float = 0.1
    background_smooth: float = 0.05
    background_edge: float = 0.1
    flat_delta_w: float = 10.0
    stages: tuple = (0.25, 0.5, 1.0)  # coarse to fine; normalized below
    smooth_changes: bool = False

    def validate(self):
        values = (self.background, self.state, self.background_smooth,
                  self.background_edge, self.flat_delta_w)
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Loss weights and threshold must be finite and nonnegative.')
        if len(self.stages) != 3 or any(not math.isfinite(v) or v <= 0 for v in self.stages):
            raise ValueError('Three positive stage weights are required.')


def resize(x, length):
    return F.adaptive_avg_pool1d(x.transpose(1, 2), length).transpose(1, 2)


def center(x, length):
    if length > x.shape[1] or (x.shape[1] - length) % 2:
        raise ValueError('A symmetric center crop is required.')
    start = (x.shape[1] - length) // 2
    return x[:, start:start + length]


def masked_mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value).to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def objective(output, x, y, cfg=LossConfig(), *, output_length=None,
              valid=None, scale=612.0, state_threshold=15.0):
    cfg.validate()
    length = output_length or x.shape[1]
    full_length = x.shape[1]
    x, y = center(x, length), center(y, length)
    residual = x - y.sum(-1, keepdim=True)
    feasible = residual[..., 0] >= -1e-5
    if valid is not None:
        feasible = feasible & center(valid.unsqueeze(-1), length)[..., 0].bool()
    reference = torch.cat([y, residual.clamp_min(0)], dim=-1)
    states = (y > state_threshold / scale).float()
    count = y.shape[-1]
    names = ('appliance', 'background', 'state', 'bg_smooth', 'bg_edge')
    terms = {name: y.new_zeros(()) for name in names}
    if cfg.smooth_changes:
        terms['bg_smooth_change'] = y.new_zeros(())
    if len(output['stages']) != 3:
        raise ValueError('MPAR-Net requires three reconstruction stages.')
    supervise_background = bool(cfg.background or cfg.background_smooth or
                                cfg.background_edge or cfg.smooth_changes)
    for stage, weight in zip(output['stages'], cfg.stages):
        size = length * stage['power'].shape[1] // full_length
        pred = center(stage['power'], size)
        logits = center(stage['state_logits'], size)
        truth, labels = resize(reference, size), resize(states, size)
        mask = resize(feasible.float().unsqueeze(-1), size)[..., 0] >= 1 - 1e-7
        factor = weight / sum(cfg.stages)
        terms['appliance'] += factor * masked_mean((pred[..., :count] - truth[..., :count]).square(), mask)
        terms['state'] += factor * masked_mean(
            F.binary_cross_entropy_with_logits(logits, labels, reduction='none'), mask)
        if pred.shape[-1] == count:
            if supervise_background:
                raise ValueError('Disable background losses for the no-background ablation.')
            continue
        if pred.shape[-1] != count + 1:
            raise ValueError('Expected K targets and one background source.')
        terms['background'] += factor * masked_mean((pred[..., count] - truth[..., count]).square(), mask)
        target_delta = torch.diff(truth[..., count], dim=1)
        pred_delta = torch.diff(pred[..., count], dim=1)
        pairs = mask[:, 1:] & mask[:, :-1]
        flat = target_delta.abs() <= cfg.flat_delta_w / scale
        terms['bg_smooth'] += factor * masked_mean(pred_delta.abs(), pairs & flat)
        terms['bg_edge'] += factor * masked_mean((pred_delta - target_delta).abs(), pairs & ~flat)
        if cfg.smooth_changes:
            terms['bg_smooth_change'] += factor * masked_mean(pred_delta.abs(), pairs & ~flat)
    loss = (terms['appliance'] + cfg.background * terms['background'] + cfg.state * terms['state']
            + cfg.background_smooth * terms['bg_smooth'] + cfg.background_edge * terms['bg_edge'])
    if cfg.smooth_changes:
        loss += cfg.background_smooth * terms['bg_smooth_change']
    return loss, terms
