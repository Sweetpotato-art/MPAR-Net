"""Portable, timestamped UK bundles; no REDD split or pool imports."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ...common import runs, sha256

PROTOCOL = Path(__file__).with_name('protocol.json')


def config(path=PROTOCOL):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    if c['targets'] != ['dishwasher', 'fridge', 'microwave', 'kettle', 'washing_machine']:
        raise ValueError('UK target order must be DW, FD, MW, KT, WM')
    w, o = c['input_length'], c['output_length']
    if w < 16 or not 0 < o <= w or w % 4 or o % 4 or (w-o) % 8:
        raise ValueError('Lengths must allow identical center crops on all three scales')
    if c['sample_seconds'] != 6 or c['scale_W'] != 612 or c['state_threshold_W'] != 15:
        raise ValueError('UK02 uses 6 s, /612 scaling and 15 W state labels')
    if len(c['sa_probabilities']) != 5 or any(not 0 <= p <= 1 for p in c['sa_probabilities']):
        raise ValueError('Five SA probabilities in [0,1] required')
    return c


def center(x, length):
    left = (x.shape[1]-length)//2
    if left < 0 or (x.shape[1]-length) % 2:
        raise ValueError('Invalid center crop')
    return x[:, left:left+length]


def valid_runs(unix, valid):
    # Split at missing samples AND timestamp jumps; never bridge an outage.
    for a, b in runs(valid):
        cuts = np.r_[a, a+1+np.flatnonzero(np.diff(unix[a:b]) != 6), b]
        for l, r in zip(cuts[:-1], cuts[1:]):
            if r > l:
                yield int(l), int(r)


def eval_plan(unix, valid, window, output):
    """Each eligible interior timestamp appears exactly once, including the tail.

    No fabricated context at segment boundaries. For the final overlapping window
    discard the already scored prefix, instead of overweighting those timestamps.
    Rows contain window_start, output_offset, emitted_count, segment_id.
    """
    rows = []
    margin = (window-output)//2
    for segment, (a, b) in enumerate(valid_runs(unix, valid)):
        if b-a < window:
            continue
        cursor = a+margin
        for s in range(a, b-window+1, output):
            rows.append((s, 0, output, segment))
            cursor = s+margin+output
        end = b-margin
        if cursor < end:
            s = b-window
            offset = cursor-(s+margin)
            rows.append((s, offset, end-cursor, segment))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 4)


def load_bundle(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError('Dataset preparation did not finish')
    for name, digest in manifest['files'].items():
        path = (root/name).resolve()
        if root not in path.parents or sha256(path) != digest:
            raise ValueError(f'Dataset integrity check failed: {name}')
    c = config(root/'protocol.json')
    arrays = {}
    for split in ('train', 'validation', 'test'):
        with np.load(root/f'{split}.npz', allow_pickle=False) as z:
            a = {k: z[k].copy() for k in z.files}
        if a['power_W'].shape != (len(a['unix']), 6):
            raise ValueError(f'Incorrect UK array shape: {split}')
        if not len(a['plan']):
            raise ValueError(f'No evaluable windows: {split}')
        arrays[split] = a
    return c, arrays, manifest


class Windows(Dataset):
    def __init__(self, array, cfg):
        self.a, self.c = array, cfg
        w, o = cfg['input_length'], cfg['output_length']
        margin = (w-o)//2
        starts = [np.arange(a, b-w+1) for a, b in valid_runs(array['unix'], array['valid']) if b-a >= w]
        starts = np.concatenate(starts) if starts else np.empty(0, dtype=np.int64)
        # Exclude only windows whose entire supervised center is infeasible.
        feasible = array['feasible'].astype(np.int64)
        counts = np.r_[0, np.cumsum(feasible)]
        self.starts = starts[(counts[starts+margin+o]-counts[starts+margin]) > 0]
        if not len(self.starts):
            raise ValueError('No training windows after quality checks')

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        values = self.a['power_W'][s:s+self.c['input_length']]/self.c['scale_W']
        return torch.from_numpy(values[:, :1].copy()), torch.from_numpy(values[:, 1:].copy())
