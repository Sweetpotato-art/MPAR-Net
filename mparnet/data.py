"""Readers for the archived REDD, UK-DALE and REFIT data formats."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .common import runs, sha256


@dataclass
class Record:
    power: np.ndarray
    unix: np.ndarray
    starts: np.ndarray
    plan: np.ndarray


def full_plan(length, window):
    if length < window:
        return np.empty((0, 4), dtype=np.int64)
    starts = list(range(0, length - window + 1, window))
    if starts[-1] != length - window:
        starts.append(length - window)
    return np.asarray([(s, 0, window, 0) for s in starts], dtype=np.int64)


class TrainWindows(Dataset):
    def __init__(self, records, window, scale):
        self.records, self.window, self.scale = records, window, scale
        self.ends = np.cumsum([len(record.starts) for record in records])
        if not len(self.ends) or self.ends[-1] == 0:
            raise ValueError('No training windows.')

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        part, local, start = self.location(index)
        record = self.records[part]
        values = record.power[start:start + self.window] / self.scale
        return torch.from_numpy(values[:, :1].copy()), torch.from_numpy(values[:, 1:].copy())

    def location(self, index):
        part = int(np.searchsorted(self.ends, index, side='right'))
        local = index - (int(self.ends[part - 1]) if part else 0)
        record = self.records[part]
        start = int(record.starts[local])
        return part, local, start


class Bundle:
    def __init__(self, root, experiment):
        self.root, self.experiment = Path(root).resolve(), experiment
        self.dataset = experiment['dataset']
        self.records = {}
        manifest = json.loads((self.root / 'manifest.json').read_text('utf-8'))
        if not manifest.get('complete'):
            raise ValueError('Dataset preparation is incomplete.')
        for name, digest in manifest['files'].items():
            path = (self.root / name).resolve()
            if self.root not in path.parents or sha256(path) != digest:
                raise ValueError(f'Dataset integrity check failed: {name}')
        self.manifest_sha256 = sha256(self.root / 'manifest.json')
        self.window = experiment['model']['window']
        self.output = experiment['output_length']
        self.scale = experiment.get('scale_W', 612.0)
        self.targets = experiment['targets']
        self.source_metadata = {}
        if self.dataset == 'redd':
            for split, files in manifest['parts'].items():
                records = []
                for name in files:
                    with np.load(self.root / name, allow_pickle=False) as z:
                        power, unix = z['power_W'].copy(), z['unix'].copy()
                    records.append(Record(power, unix, np.arange(max(0, len(power) - self.window + 1)),
                                          full_plan(len(power), self.window)))
                self.records[split] = records
        elif self.dataset == 'ukdale':
            from .datasets.ukdale.data import config, Windows
            protocol = config(self.root / 'protocol.json')
            self.source_metadata = protocol
            if protocol['targets'] != self.targets or protocol['input_length'] != self.window or protocol['output_length'] != self.output:
                raise ValueError('UK-DALE bundle and experiment differ.')
            for split in ('train', 'validation', 'test'):
                with np.load(self.root / f'{split}.npz', allow_pickle=False) as z:
                    array = {k: z[k].copy() for k in z.files}
                starts = Windows(array, protocol).starts if split == 'train' else np.empty(0, np.int64)
                self.records[split] = [Record(array['power_W'], array['unix'], starts, array['plan'])]
        elif self.dataset == 'refit':
            from .datasets.refit.common import config
            protocol = config(self.root / 'config.json')
            self.source_metadata = protocol
            if [d['name'] for d in protocol['targets']] != self.targets or protocol['window'] != self.window:
                raise ValueError('REFIT bundle and experiment differ.')
            for split in ('train', 'validation', 'test'):
                folder = self.root / split
                power = np.load(folder / 'power.npy', mmap_mode='r')
                # Archived REFIT bundles store the UTC grid bounds in config.json.
                from datetime import datetime
                # Interpret naive protocol dates explicitly as UTC, not local time.
                from datetime import timezone
                start = datetime.fromisoformat(protocol['splits'][split][0]).replace(tzinfo=timezone.utc).timestamp()
                unix = int(start) + np.arange(len(power), dtype=np.int64) * protocol['sample_seconds']
                starts = np.load(folder / 'train_starts.npy', mmap_mode='r') if split == 'train' else np.empty(0, np.int64)
                plan = np.load(folder / 'eval_plan.npy')
                if plan.shape[1] == 3:
                    plan = np.column_stack([plan, np.zeros(len(plan), dtype=np.int64)])
                self.records[split] = [Record(power, unix, starts, plan)]
        else:
            raise ValueError('Unknown dataset.')
        for split, records in self.records.items():
            for record in records:
                if record.power.shape != (len(record.unix), 1 + len(self.targets)):
                    raise ValueError(f'Incorrect power shape: {split}')
                if np.any(np.diff(record.unix) <= 0):
                    raise ValueError(f'Non-increasing timestamps: {split}')
                if record.plan.ndim != 2 or record.plan.shape[1] != 4:
                    raise ValueError(f'Invalid evaluation plan: {split}')
        self.train = TrainWindows(self.records['train'], self.window, self.scale)

    def evaluation_plans(self, split, mode='continuous'):
        records = self.records[split]
        if mode == 'continuous':
            return [r.plan for r in records]
        if mode != 'legacy' or self.dataset != 'redd':
            raise ValueError('The legacy sampled protocol applies only to REDD.')
        lengths = np.asarray([len(r.power) - self.window + 1 for r in records])
        ends = np.cumsum(lengths)
        plans = [[] for _ in records]
        for index in range(0, int(ends[-1]), self.window):
            part = int(np.searchsorted(ends, index, side='right'))
            start = index - (int(ends[part - 1]) if part else 0)
            plans[part].append((start, 0, self.window, 0))
        return [np.asarray(p, dtype=np.int64).reshape(-1, 4) for p in plans]
