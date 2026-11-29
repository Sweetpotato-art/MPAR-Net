"""Memory-mapped full-window training and chronological, nonduplicating evaluation."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import config, sha256


def verify_manifest(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError('Dataset preparation did not complete')
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents or sha256(path) != expected:
            raise ValueError(f'Dataset hash mismatch or unsafe path: {name}')
    return manifest


class Windows(Dataset):
    def __init__(self, root, split, evaluation=False):
        self.root, self.split, self.evaluation = Path(root), split, evaluation
        self.cfg = config(self.root / 'config.json')
        self.power = np.load(self.root / split / 'power.npy', mmap_mode='r')
        self.indices = np.load(self.root / split / ('eval_plan.npy' if evaluation else 'train_starts.npy'), mmap_mode='r')

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('power', None); state.pop('indices', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.power = np.load(self.root / self.split / 'power.npy', mmap_mode='r')
        name = 'eval_plan.npy' if self.evaluation else 'train_starts.npy'
        self.indices = np.load(self.root / self.split / name, mmap_mode='r')

    def __getitem__(self, i):
        entry = self.indices[i]
        start = int(entry[0] if self.evaluation else entry)
        array = self.power[start:start+self.cfg['window']].copy()
        if array.shape != (self.cfg['window'], 1+len(self.cfg['targets'])) or not np.isfinite(array).all():
            raise ValueError('Invalid input window')
        x = torch.from_numpy(array[:, :1] / self.cfg['scale_W'])
        y = torch.from_numpy(array[:, 1:] / self.cfg['scale_W'])
        state = torch.from_numpy((array[:, 1:] > self.cfg['state_threshold_W']).astype(np.float32))
        if self.evaluation:
            return x, y, state, np.array(entry, copy=True)
        return x, y, state
