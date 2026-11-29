"""MPAR-Net: measured-power allocation and multiscale source reconstruction.

Input/output layouts: B,T,1 and B,T,K+1. State-dict keys are retained
from the experiment implementation. Third-party block attribution: vendor/UPSTREAM.json.
"""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.network import GlobalBlock, LocalBlock, SpkAttention


@dataclass(frozen=True)
class ModelConfig:
    window: int = 864
    width: int = 64
    heads: int = 4
    local_kernel: int = 9
    dropout: float = .1
    ablation: str = 'C0'
    appliances: int = 4  # REDD default; UK-DALE has five targets plus background.

    def validate(self):
        if not isinstance(self.appliances, int) or self.appliances < 1:
            raise ValueError('A positive appliance count is required')
        if self.ablation not in ('C0', 'A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'G1', 'G2', 'G3',
                                 'PA0', 'PA1', 'PA2', 'PA3'):
            raise ValueError('Unknown MPAR-Net ablation')
        if self.window < 16 or self.window % 4:
            raise ValueError('Window must be >=16 and divisible by four')
        if self.heads < 1 or self.width < self.heads or self.width % self.heads:
            raise ValueError('Width must be divisible by heads')
        if self.local_kernel < 1 or self.local_kernel % 2 != 1 or not 0 <= self.dropout < 1:
            raise ValueError('Use an odd positive kernel and dropout in [0,1)')


class GLPair(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.global_block = GlobalBlock(cfg.width, cfg.heads, cfg.dropout)
        self.local_block = LocalBlock(cfg.width, cfg.local_kernel, cfg.dropout)
        self.mode = 'C0'

    def forward(self, h, position):
        if self.mode != 'G1':
            h = self.global_block(h, position)  # B,C,T
        if self.mode != 'G2':
            h = self.local_block(h.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return h


class StandardTimeBlock(nn.Module):
    """Ordinary temporal MHA + ReLU FFN, post-norm residuals as in MAT.

    No convolution/gating/LayerScale or new positional encoding is introduced.
    need_weights=False avoids materializing unused attention matrices on A100.
    """
    def __init__(self, cfg, hidden):
        super().__init__()
        c = cfg.width
        self.attention = nn.MultiheadAttention(c, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)
        self.ff = nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(hidden, c))

    def forward(self, x):
        x = self.norm1(x + self.drop1(self.attention(x, x, x, need_weights=False)[0]))
        return self.norm2(x + self.drop2(self.ff(x)))


class StandardTimePair(nn.Module):
    def __init__(self, cfg, hidden):
        super().__init__()
        self.blocks = nn.Sequential(StandardTimeBlock(cfg, hidden), StandardTimeBlock(cfg, hidden))

    def forward(self, h, position=None):
        return self.blocks(h.transpose(1, 2)).transpose(1, 2).contiguous()


class FiveSplit(nn.Module):
    def __init__(self, width, sources=5):
        super().__init__()
        self.sources = sources
        self.project = nn.Sequential(nn.Conv1d(width, 4 * sources * width, 1), nn.GLU(dim=1),
                                     nn.Conv1d(2 * sources * width, sources * width, 1))
        self.norm = nn.GroupNorm(1, width, eps=1e-8)

    def remove_last_source(self):
        """PA0: shrink both GLU halves and output projection, retaining coefficients.

        Allocate under fork_rng so construction consumes exactly the C0 RNG stream.
        No unused background output or latent projection channels remain trainable.
        """
        first, _, last = self.project
        c = first.in_channels
        sources = self.sources - 1
        if sources < 1:
            raise ValueError('Cannot remove the only source')
        old_half, new_half = first.out_channels // 2, 2 * sources * c
        rows = torch.cat([torch.arange(new_half), torch.arange(old_half, old_half+new_half)])
        with torch.random.fork_rng(devices=[]):
            a = nn.Conv1d(c, 2*new_half, 1)
            b = nn.Conv1d(new_half, sources*c, 1)
        with torch.no_grad():
            a.weight.copy_(first.weight[rows]); a.bias.copy_(first.bias[rows])
            b.weight.copy_(last.weight[:sources*c, :new_half]); b.bias.copy_(last.bias[:sources*c])
        self.project = nn.Sequential(a, nn.GLU(dim=1), b)
        self.sources = sources

    def forward(self, h):
        b, c, t = h.shape
        return self.norm(self.project(h).reshape(b * self.sources, c, t)).reshape(b, self.sources, c, t)


class Reconstruction(nn.Module):
    def __init__(self, cfg, has_previous):
        super().__init__()
        c = cfg.width
        self.appliances = cfg.appliances
        self.has_background = True
        self.fusion = nn.Conv1d(2*c+2, c, 1) if has_previous else None
        self.feedback_power = cfg.ablation != 'A3'
        self.joint_allocation = True
        self.state_heads = nn.ModuleList([nn.Conv1d(c, 1, 1) for _ in range(cfg.appliances)])
        self.state_embedding = nn.Conv1d(1, c, 1)
        self.condition = nn.Conv1d(2*c, c, 1)
        self.gl = GLPair(cfg)
        self.exchange = SpkAttention(in_channels=c, num_mha_heads=cfg.heads, dropout_rate=cfg.dropout)
        self.power_heads = nn.ModuleList([nn.Conv1d(c, 1, 1) for _ in range(cfg.appliances)])
        self.background_head = nn.Sequential(nn.Conv1d(c, c, 5, padding=2), nn.GELU(),
                                             nn.Conv1d(c, 1, 1))

    def forward(self, skip, mains, position, previous=None):
        b, j, c, t = skip.shape
        if self.fusion is None:
            if previous is not None:
                raise ValueError('D2 has no preceding reconstruction')
            h = skip
        else:
            if previous is None:
                raise ValueError('D1/D0 require previous features, states and power')
            hp, sp, pp = previous
            if not self.feedback_power:
                pp = torch.zeros_like(pp)  # Keep fusion dimensions; no P path, not detach(P).
            def up(x):
                return F.interpolate(x.reshape(b*j, -1, x.shape[-1]), size=t, mode='nearest')
            # Background has no state label. Its state-conditioning scalar is zero.
            if self.has_background:
                sp = torch.cat([sp, sp.new_zeros(b, 1, sp.shape[-1])], dim=1)
            sp = sp.unsqueeze(2)
            h = self.fusion(torch.cat([skip.reshape(b*j, c, t), up(hp), up(sp), up(pp)], 1))
            h = h.reshape(b, j, c, t)
        logits = torch.cat([head(h[:, k]) for k, head in enumerate(self.state_heads)], 1)
        state = torch.sigmoid(logits)
        embedded = self.state_embedding(state.reshape(b*self.appliances, 1, t)).reshape(b, self.appliances, c, t)
        if self.has_background:
            embedded = torch.cat([embedded, embedded.new_zeros(b, 1, c, t)], 1)
        h = self.condition(torch.cat([h, embedded], 2).reshape(b*j, 2*c, t))
        h = self.gl(h, position)
        h = self.exchange(h, num_spk=j).reshape(b, j, c, t)
        scores = [head(h[:, k]) for k, head in enumerate(self.power_heads)]
        if self.has_background:
            scores.append(self.background_head(h[:, self.appliances]))
        scores = torch.cat(scores, 1)
        # Float32 allocation keeps the constraint accurate even if AMP is added later.
        share = (torch.softmax(scores.float(), dim=1) if self.joint_allocation
                 else torch.sigmoid(scores.float() - math.log(float(self.appliances))))
        power = share * F.adaptive_avg_pool1d(mains.float(), t)
        stage = {'power': power.transpose(1, 2), 'state_logits': logits.transpose(1, 2),
                 'state': state.transpose(1, 2), 'allocation': share.transpose(1, 2)}
        return stage, (h, state, power.unsqueeze(2))


class MPARNet(nn.Module):
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        c = cfg.width
        self.input_projection = nn.Sequential(nn.Conv1d(1, c, 5, padding=2), nn.GELU())
        self.encoders = nn.ModuleList([GLPair(cfg) for _ in range(3)])
        self.down = nn.ModuleList([nn.Sequential(nn.Conv1d(c, c, 5, stride=2, padding=2, groups=c),
                                                 nn.BatchNorm1d(c), nn.GELU()) for _ in range(2)])
        self.splits = nn.ModuleList([FiveSplit(c, cfg.appliances+1) for _ in range(3)])
        self.decoders = nn.ModuleList([Reconstruction(cfg, k > 0) for k in range(3)])
        self.max_positions = cfg.window // 4
        self.relative_position = nn.Embedding(2*self.max_positions, c//cfg.heads)
        # Construct C0 first, then apply interventions. Common weights AND the
        # post-construction RNG state stay identical for a given seed.
        self.reference_parameters = sum(p.numel() for p in self.parameters())
        self.standard_ffn_width = None
        for i, decoder in enumerate(self.decoders):
            decoder.joint_allocation = not (cfg.ablation in ('A2', 'PA0', 'PA1') or
                                            (cfg.ablation == 'A1' and i < 2))
        if cfg.ablation == 'PA0':
            for split in self.splits:
                split.remove_last_source()
            for decoder in self.decoders:
                decoder.has_background = False
                decoder.background_head = None
        pairs = list(self.encoders) + [decoder.gl for decoder in self.decoders]
        if cfg.ablation in ('G1', 'G2'):
            for pair in pairs:
                pair.mode = cfg.ablation
                if cfg.ablation == 'G1':
                    pair.global_block = nn.Identity()
                else:
                    pair.local_block = nn.Identity()
        if cfg.ablation == 'G3':
            # Match active parameters before training, including the removed
            # relative-position bank. Two standard blocks have this affine count.
            budget = sum(p.numel() for p in pairs[0].parameters()) + self.relative_position.weight.numel()/6
            hidden = max(1, round((budget - (8*c*c + 18*c))/(4*c + 2)))
            self.standard_ffn_width = hidden
            with torch.random.fork_rng(devices=[]):
                for i in range(3):
                    self.encoders[i] = StandardTimePair(cfg, hidden)
                    self.decoders[i].gl = StandardTimePair(cfg, hidden)
        if cfg.ablation in ('G1', 'G3'):
            self.relative_position = None  # No unused trainable position bank.

    def forward(self, x):
        """x: nonnegative mains/612, [B,T,1]. No appliance labels enter forward."""
        if x.ndim != 3 or x.shape[-1] != 1 or x.shape[1] != self.cfg.window:
            raise ValueError(f'Expected [B,{self.cfg.window},1]')
        mains = x.transpose(1, 2)
        length = x.shape[1] // 4
        position = None
        if self.relative_position is not None:
            index = torch.arange(length, device=x.device)
            relative = (index[:, None]-index[None, :]).clamp(-self.max_positions, self.max_positions-1)
            position = self.relative_position(relative+self.max_positions)
        h = self.input_projection(mains)
        skips = []
        for i, encoder in enumerate(self.encoders):
            h = encoder(h, position)
            skips.append(self.splits[i](h))
            if i < 2:
                h = self.down[i](h)
        stages, previous = [], None
        for decoder, skip in zip(self.decoders, reversed(skips)):
            stage, previous = decoder(skip, mains, position, previous)
            stages.append(stage)
        return {'power': stages[-1]['power'], 'state': stages[-1]['state'], 'stages': stages}

    def architecture(self):
        return {**asdict(self.cfg), 'scales': [self.cfg.window, self.cfg.window//2, self.cfg.window//4],
                'sources': (['dishwasher', 'fridge', 'microwave', 'washer_dryer']
                            if self.cfg.appliances == 4 else
                            [f'appliance_{j}' for j in range(self.cfg.appliances)]) +
                           ([] if self.cfg.ablation == 'PA0' else ['background']),
                'explicit_background': self.cfg.ablation != 'PA0',
                'encoder_GL_pairs_per_scale': 0 if self.cfg.ablation == 'G3' else 1,
                'decoder_GL_pairs_per_scale': 0 if self.cfg.ablation == 'G3' else 1,
                'active_global_blocks': 0 if self.cfg.ablation in ('G1','G3') else 6,
                'active_local_blocks': 0 if self.cfg.ablation in ('G2','G3') else 6,
                'standard_time_blocks_per_scale': 2 if self.cfg.ablation == 'G3' else 0,
                'split_parameters': 'independent_per_scale', 'decoder_parameters': 'shared_across_sources_within_scale',
                'state_usage': 'early_feature_conditioning_not_terminal_power_gate',
                'constraint': ('independent_mains_bounded_shares' if self.cfg.ablation in ('A2', 'PA0', 'PA1') else
                               'joint_only_at_D0' if self.cfg.ablation == 'A1' else
                               ('five_nonnegative_powers_sum_to_measured_mains_at_every_scale'
                                if self.cfg.appliances == 4 else 'nonnegative_sources_sum_to_mains_at_every_scale')),
                'joint_allocation_D2_D1_D0': [d.joint_allocation for d in self.decoders],
                'power_feedback': self.cfg.ablation != 'A3',
                'temporal_variant': self.cfg.ablation if self.cfg.ablation.startswith('G') else 'GL',
                'standard_ffn_width': self.standard_ffn_width,
                'C0_reference_parameters': self.reference_parameters,
                'parameters': sum(p.numel() for p in self.parameters()),
                'upstream': 'mparnet/vendor/UPSTREAM.json'}
