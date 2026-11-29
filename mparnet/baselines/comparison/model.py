"""Pinned baseline architectures with explicit project protocol adapters."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.stnilm import STNILM
from .vendor.energformer import Energformer
from .vendor.tsilnet import TSILNet, ResidualSelfAttention
from .vendor.attention import Attention


NAMES = {'stnilm': 'STNILM', 'energformer': 'Energformer', 'tsilnet': 'TSILNet'}
LEARNING_RATES = {'stnilm': 1e-3, 'energformer': 1e-4, 'tsilnet': 1e-4}


@dataclass(frozen=True)
class Config:
    method: str
    input_length: int
    output_length: int
    kernel: str = 'efficient'

    @property
    def window(self):
        return self.input_length

    def validate(self):
        if self.method not in NAMES or self.kernel not in ('reference', 'efficient'):
            raise ValueError('Unknown architecture or attention kernel')
        if not 0 < self.output_length <= self.input_length or self.input_length % 2 or (self.input_length-self.output_length) % 2:
            raise ValueError('Require positive, center-aligned lengths and an even input length')


class SDPA(Attention):
    """Same unmasked scaled attention; unused attention matrix is not materialized."""
    def forward(self, query, key, value, mask=None, dropout=None):
        if mask is not None:
            raise ValueError('This baseline uses unmasked attention only')
        probability = dropout.p if dropout is not None and dropout.training else 0.
        return F.scaled_dot_product_attention(query, key, value, dropout_p=probability), None


class EfficientResidualAttention(ResidualSelfAttention):
    def forward(self, inputs):
        tokens = inputs.transpose(1, 2)
        outputs, _ = self.SA(tokens, tokens, tokens, need_weights=False)
        return inputs+outputs.transpose(1, 2), None


class CorrectedEnergformer(Energformer):
    """Fix upstream positional encoding using sequence length, not c_in=1."""
    def forward(self, x):
        tokens = self.embedding(x).transpose(1, 2)
        tokens = tokens+self.pe(tokens)
        return self.output_ffn(self.encoder(tokens)).transpose(1, 2)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        if cfg.method == 'stnilm':
            self.network = STNILM(window_size=cfg.input_length, c_in=1, c_out=1,
                                  n_experts=10, dp_rate=.1, weight_moe=.1)
            if cfg.kernel == 'efficient':
                for layer in self.network.transformer_blocks:
                    layer.attention.attention = SDPA()
        elif cfg.method == 'energformer':
            self.network = CorrectedEnergformer()
        else:
            self.network = TSILNet(c_in=1, window_size=cfg.input_length)
            if cfg.kernel == 'efficient':
                for block in self.network.tstcn.network:
                    # Reuse the existing parameter objects without reinitializing RNG.
                    for name in ('rsa1', 'rsa2'):
                        getattr(block, name).__class__ = EfficientResidualAttention

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.cfg.input_length or x.shape[2] not in (1, 9):
            raise ValueError('Expected [batch, input_length, 1 power channel] (or shared adapter calendar fields)')
        # These three methods receive only aggregate power, never calendar features.
        # Canonical strides even when a singleton channel would let contiguous()
        # retain different layouts for power-only versus calendar-tagged batches.
        aggregate = x[..., 0].contiguous().unsqueeze(1)
        out = self.network(aggregate)
        power, auxiliary = out if isinstance(out, tuple) else (out, None)
        power = power.transpose(1, 2)
        margin = (self.cfg.input_length-self.cfg.output_length)//2
        power = power[:, margin:margin+self.cfg.output_length]
        if power.shape != (x.shape[0], self.cfg.output_length, 1):
            raise RuntimeError('Unexpected baseline output length')
        return {'power': power, 'router_loss': auxiliary}


def loss_components(out, target, mask):
    prediction = out['power']
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError('Prediction/target/mask shape or mask dtype mismatch')
    if not mask.any():
        raise ValueError('No valid supervised points')
    mse = (prediction-target).square()[mask].mean()
    auxiliary = out.get('router_loss')
    auxiliary = mse.new_zeros(()) if auxiliary is None else auxiliary
    return mse, auxiliary


def objective(out, target, mask):
    mse, auxiliary = loss_components(out, target, mask)
    return mse+.1*auxiliary
