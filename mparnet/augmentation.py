"""Seeded event replacement with amplitude/time scaling and background insertion.

Operators follow the MAT sample-augmentation procedure; source material remains
external. See docs/data.md for provenance requirements and the REDD legacy gate.
"""
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.stats import truncnorm
from torch.utils.data import default_collate


class Augment:
    def __init__(self, root, experiment, seed, *, enabled=True, allow_legacy=False):
        self.root, self.cfg = Path(root), experiment
        self.rng = np.random.RandomState(seed)
        self.enabled, self.loaded = enabled, False
        self.allow_legacy = allow_legacy

    def load(self):
        import json
        sources = json.loads((self.root / 'sa_sources.json').read_text('utf-8'))
        names = [g['name'] if isinstance(g, dict) else g for g in sources['groups']]
        if names[:len(self.cfg['targets'])] != self.cfg['targets']:
            raise ValueError('SA target identities/order differ from the experiment.')
        if sources.get('historical_validation_overlap') and not self.allow_legacy:
            raise ValueError('The REDD legacy pool overlaps validation sources. Use training-only pools, '
                             'disable augmentation, or explicitly acknowledge it with --allow-legacy-redd-pool.')
        with np.load(self.root / 'sa_pool.npz', allow_pickle=False) as z:
            # NPZ indexing decompresses a whole field. Cache once, not per event.
            group_ids, offsets, power = z['pool_id'], z['offsets'], z['power']
            off, off_offsets = z['off'], z['off_offsets']
            house_ids = z['house_id'] if 'house_id' in z.files else np.zeros(len(group_ids), dtype=int)
            groups = int(group_ids.max()) + 1
            self.pools = []
            for group in range(groups):
                houses = []
                for house in np.unique(house_ids[group_ids == group]):
                    ids = np.flatnonzero((group_ids == group) & (house_ids == house))
                    houses.append([power[offsets[i]:offsets[i + 1]].copy() for i in ids])
                if not houses:
                    raise ValueError('Every SA group must contain events.')
                self.pools.append(houses)
            self.off = [off[a:b][off[a:b] <= self.cfg['model']['window']].copy()
                        for a, b in zip(off_offsets[:-1], off_offsets[1:])]
        count = len(self.cfg['targets'])
        if len(self.pools) < count or len(self.off) != len(self.pools):
            raise ValueError('Incomplete SA pools.')
        self.off[count:] = [np.empty(0, dtype=int) for _ in self.off[count:]]
        self.loaded = True

    def event(self, group, length):
        rng = self.rng
        def draw():
            house = self.pools[group][rng.randint(len(self.pools[group]))]
            return house[rng.randint(len(house))].copy()
        signal = draw()
        while len(signal) < 2 * self.cfg['output_length']:
            if rng.rand(1) < .5:
                break
            extra = draw()
            durations = self.off[group]
            if len(durations) > 100 or (len(durations) > 10 and rng.rand(1) < .7):
                gap = int(durations[rng.randint(len(durations))])
            else:
                gap = int(rng.randint(0, length // 4))
            signal = np.concatenate([signal, np.zeros(gap), extra])
        return torch.from_numpy(signal) / self.cfg.get('scale_W', 612.0)

    def scale(self):
        mu, sigma = 1., .2
        return truncnorm((mu - 2 * sigma - mu) / sigma, (mu + 2 * sigma - mu) / sigma,
                         loc=mu, scale=sigma).rvs(1, random_state=self.rng)

    def stretch(self, signal):
        length = len(signal) // 2
        step = self.scale()
        result = interp1d(np.arange(len(signal)), signal.reshape(-1).numpy())(
            np.arange(0, len(signal) - 1, step))
        return torch.from_numpy(np.pad(result[:length], (0, max(0, length - len(result)))))

    def __call__(self, samples):
        x, y = default_collate(samples)
        original_valid = x[..., 0] - y.sum(-1) >= -1e-5
        if not self.enabled:
            return x.float(), y.float(), original_valid
        if not self.loaded:
            self.load()
        old_x, old_y = x.clone(), y.clone()
        count, window = y.shape[-1], x.shape[1]
        probs = self.cfg['sa_probabilities'] + [self.cfg.get('background_probability', .1)] * (len(self.pools) - count)
        for i in range(len(x)):
            for j, probability in enumerate(probs):
                if self.rng.rand(1) >= probability:
                    continue
                if j < count:
                    x[i, :, 0] -= y[i, :, j]
                    y[i, :, j].zero_()
                signal = self.event(j, 2 * window)
                mode = int(self.rng.choice(4, 1, p=[.25] * 4)[0])
                if mode in (2, 3):
                    signal = self.stretch(signal)
                if mode in (1, 3):
                    signal = signal * torch.from_numpy(self.scale())
                output_length = self.cfg['output_length']
                # REFIT and REDD augment full windows; UK uses its center-output insertion range.
                offset = int(self.rng.randint((window - output_length) // 2 - len(signal),
                                              (window + output_length) // 2))
                inserted = torch.zeros(window)
                left, right = max(offset, 0), min(offset + len(signal), window)
                if right > left:
                    inserted[left:right] = signal[left - offset:right - offset]
                if j < count:
                    y[i, :, j] += inserted
                x[i, :, 0] += inserted
        rejected = (x < 0).flatten(1).any(1)
        x[rejected], y[rejected] = old_x[rejected], old_y[rejected]
        valid = x[..., 0] - y.sum(-1) >= -1e-5
        if self.cfg['dataset'] == 'refit':
            valid &= original_valid
        if not torch.isfinite(x).all() or not torch.isfinite(y).all() or (x < 0).any() or (y < 0).any():
            raise FloatingPointError('Invalid augmented sample.')
        return x.float(), y.float(), valid
