"""Layout/crop adapter around the pinned EDF model, with equivalent SDPA attention."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.config import NILMFormerConfig
from .vendor.model import NILMFormer as OfficialNILMFormer
from .vendor.transformer import DiagonnalyMaskedSelfAttention


@dataclass(frozen=True)
class Config:
    input_length: int = 864
    output_length: int = 864
    attention: str = 'sdpa'


class SDPAAttention(DiagonnalyMaskedSelfAttention):
    """Same diagonal exclusion, projections, scale and dropout as upstream manual attention.

    PyTorch SDPA bool True means allowed, opposite to masked_fill's forbidden mask.
    No parameters are replaced or reinitialized when selecting this implementation.
    """
    def forward(self, x):
        b, length, _ = x.shape
        q, k, v = [layer(x).view(b, length, self.n_heads, self.head_dim).transpose(1, 2)
                   for layer in (self.wq, self.wk, self.wv)]
        allowed = ~torch.eye(length, dtype=torch.bool, device=x.device)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                  dropout_p=self.dropout if self.training else 0.)
        out = out.transpose(1, 2).contiguous().view(b, length, -1)
        return self.out_dropout(self.wo(out))


class NILMFormer(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        if not 0 < cfg.output_length <= cfg.input_length or (cfg.input_length-cfg.output_length) % 2:
            raise ValueError('Invalid center-output length')
        if cfg.attention not in ('manual', 'sdpa'):
            raise ValueError('Unknown attention backend')
        self.cfg = cfg
        self.network = OfficialNILMFormer(NILMFormerConfig())
        if cfg.attention == 'sdpa':
            for layer in self.network.modules():
                if isinstance(layer, DiagonnalyMaskedSelfAttention):
                    layer.__class__ = SDPAAttention

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.cfg.input_length, 9):
            raise ValueError('Expected [batch, input_length, aggregate + 8 time features]')
        full = self.network(x.transpose(1, 2)).transpose(1, 2)
        left = (self.cfg.input_length-self.cfg.output_length)//2
        return {'power': full[:, left:left+self.cfg.output_length]}


def objective(output, target, mask):
    power = output['power']
    if power.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError('MSE target/mask shape or dtype mismatch')
    if not mask.any():
        raise ValueError('No feasible supervised points')
    return (power[mask]-target[mask]).square().mean()
