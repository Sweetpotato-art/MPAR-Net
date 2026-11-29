"""Evaluate timestamp-aligned predictions, with explicit REDD coverage modes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from .common import write_json
from .data import Bundle
from .metrics import summarize
from .model import ModelConfig, MPARNet


def read_checkpoint(path, device='cpu'):
    # Only load a checkpoint obtained from a trusted source: torch checkpoints
    # can contain executable pickle objects. Never load arbitrary downloads.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if 'model' not in saved or 'experiment' not in saved:
        raise ValueError('Expected a release-format checkpoint with model and experiment. '
                         'See docs/reproducibility.md for importing research checkpoints.')
    experiment = saved['experiment']
    model = MPARNet(ModelConfig(**experiment['model'])).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    return model, experiment, saved


@torch.inference_mode()
def predict(model, bundle, split='validation', *, device='cpu', batch_size=32, mode='continuous'):
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    model.eval()
    pieces = {name: [] for name in ('unix', 'truth_W', 'power_W', 'state_probability', 'record_id')}
    margin = (bundle.window - bundle.output) // 2
    plans = bundle.evaluation_plans(split, mode)
    for rid, (record, plan) in enumerate(zip(bundle.records[split], plans)):
        if not len(plan):
            continue
        # Continuous mode averages overlapping REDD tail predictions. UK/REFIT
        # emit nonduplicate portions prescribed by their chronological plans.
        sums = np.zeros((len(record.power), len(bundle.targets) + 1), np.float64)
        states = np.zeros((len(record.power), len(bundle.targets)), np.float64)
        counts = np.zeros(len(record.power), np.int64)
        sampled = []
        for first in range(0, len(plan), batch_size):
            rows = plan[first:first + batch_size]
            values = np.stack([record.power[int(s):int(s)+bundle.window, :1] for s in rows[:, 0]])
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Meter inputs must be finite and nonnegative.')
            x = torch.from_numpy((values / bundle.scale).astype(np.float32)).to(device)
            output = model(x)
            p = output['power'][:, margin:margin+bundle.output].cpu().numpy().astype(np.float64) * bundle.scale
            q = output['state'][:, margin:margin+bundle.output].cpu().numpy().astype(np.float64)
            if p.shape[-1] == len(bundle.targets):
                # PA0 has no learned residual; export signed remainder for diagnostics.
                mains = values[:, margin:margin+bundle.output].astype(np.float64)
                p = np.concatenate([p, mains - p.sum(-1, keepdims=True)], axis=-1)
            for i, (s, offset, number, _) in enumerate(rows):
                s, offset, number = int(s), int(offset), int(number)
                if s < 0 or s + bundle.window > len(record.power) or offset < 0 or offset + number > bundle.output:
                    raise ValueError('Evaluation plan exceeds a real window/output.')
                a = s + margin + offset
                b = a + number
                pp, qq = p[i, offset:offset+number], q[i, offset:offset+number]
                if mode == 'legacy':
                    sampled.append((a, b, pp, qq))
                else:
                    sums[a:b] += pp
                    states[a:b] += qq
                    counts[a:b] += 1
        if mode == 'legacy':
            indices = np.concatenate([np.arange(a, b) for a, b, _, _ in sampled])
            power = np.concatenate([p for _, _, p, _ in sampled])
            probability = np.concatenate([q for _, _, _, q in sampled])
        else:
            indices = np.flatnonzero(counts)
            power = sums[indices] / counts[indices, None]
            probability = states[indices] / counts[indices, None]
        measured = record.power[indices].astype(np.float64)
        # Keep signed measured residuals at evaluation; no clipping/masking.
        truth = np.concatenate([measured[:, 1:], measured[:, :1] - measured[:, 1:].sum(-1, keepdims=True)], axis=-1)
        pieces['unix'].append(record.unix[indices])
        pieces['truth_W'].append(truth)
        pieces['power_W'].append(power)
        pieces['state_probability'].append(probability)
        pieces['record_id'].append(np.full(len(indices), rid, np.int32))
    if not pieces['unix']:
        raise ValueError('No evaluation timestamps.')
    arrays = {name: np.concatenate(values) for name, values in pieces.items()}
    metrics = summarize(arrays['truth_W'][:, :len(bundle.targets)], arrays['power_W'][:, :len(bundle.targets)],
                        arrays['state_probability'], bundle.targets,
                        block=bundle.experiment.get('sae_block', 1200),
                        threshold_w=bundle.experiment.get('state_threshold_W', 15),
                        state_mode=bundle.experiment.get('f1_mode', 'power'))
    metrics.update(split=split, coverage_mode=mode, scored_points=len(arrays['unix']),
                   dataset_manifest_sha256=bundle.manifest_sha256)
    return metrics, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--mode', choices=('continuous', 'legacy'), default='continuous')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new evaluation directory.')
    model, experiment, checkpoint = read_checkpoint(args.checkpoint, args.device)
    bundle = Bundle(args.data_root, experiment)
    metrics, arrays = predict(model, bundle, args.split, device=args.device, batch_size=args.batch_size, mode=args.mode)
    args.output.mkdir(parents=True)
    write_json(args.output / 'metrics.json', metrics)
    np.savez_compressed(args.output / 'predictions.npz', **arrays)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
