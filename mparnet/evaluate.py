"""Table-I/II scoring on the manuscript's dataset-specific timestamp plans."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .common import write_json
from .data import Bundle
from .metrics import summarize


def read_checkpoint(path, device='cpu'):
    # Load only checkpoints obtained from a trusted source (pickle may execute code).
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if 'model' not in saved or 'experiment' not in saved:
        raise ValueError('Expected a release-format checkpoint; see docs/reproducibility.md.')
    from .baselines.models import build
    experiment = saved['experiment']
    model = build(experiment).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    return model, experiment, saved


@torch.inference_mode()
def predict(model, bundle, split='validation', *, device='cpu', batch_size=32,
            mode=None, target_index=None):
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    experiment = bundle.experiment
    mode = mode or experiment.get(f'{split}_mode', 'legacy' if split == 'test' and bundle.dataset == 'redd' else 'continuous')
    method = experiment.get('method', 'mparnet')
    if experiment.get('sampler_policy') == 'legacy_global':
        # Historical MAT REDD evaluation created one DataLoader iterator using
        # the global Torch RNG. Retain its base-seed draw for the next epoch.
        torch.empty((), dtype=torch.int64).random_().item()
    if target_index is not None and not 0 <= target_index < len(bundle.targets):
        raise ValueError('Invalid target index.')
    names = bundle.targets if target_index is None else [bundle.targets[target_index]]
    count = len(names)
    columns = count + int(target_index is None)
    model.eval()
    fields = ('unix', 'index', 'truth_W', 'power_W', 'raw_power_W', 'state_probability', 'record_id')
    pieces = {name: [] for name in fields}
    margin = (bundle.window - bundle.output) // 2
    plans = bundle.evaluation_plans(split, mode)
    for rid, (record, plan) in enumerate(zip(bundle.records[split], plans)):
        if not len(plan):
            continue
        calendar = None
        if method == 'nilmformer':
            from .baselines.calendar import calendar_features
            calendar = calendar_features(record.unix, 'US/Eastern' if bundle.dataset == 'redd' else 'Europe/London')
        sums = {k: np.zeros((len(record.power), columns), np.float64) for k in ('power', 'raw')}
        states = np.zeros((len(record.power), count), np.float64)
        hits = np.zeros(len(record.power), np.int64)
        sampled = []
        has_state = True
        for first in range(0, len(plan), batch_size):
            rows = plan[first:first + batch_size]
            values = np.stack([record.power[int(s):int(s)+bundle.window, :1] for s in rows[:, 0]])
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Meter inputs must be finite and nonnegative.')
            x = (values / bundle.scale).astype(np.float32)
            if calendar is not None:
                x = np.concatenate([x, np.stack([calendar[int(s):int(s)+bundle.window] for s in rows[:, 0]])], -1)
            output = model(torch.from_numpy(x).to(device))
            start = margin if output['power'].shape[1] == bundle.window else 0
            if output['power'].shape[1] not in (bundle.window, bundle.output):
                raise ValueError('Output does not match the declared input/output lengths.')
            raw = (output['power'][:, start:start+bundle.output].cpu().numpy() * bundle.scale).astype(np.float64)
            p = np.maximum(raw, 0) if method != 'mparnet' else raw.copy()
            q = output.get('state')
            has_state = q is not None
            q = (q[:, start:start+bundle.output].cpu().numpy().astype(np.float64) if has_state
                 else np.full((*p.shape[:2], count), np.nan))
            if target_index is None and p.shape[-1] == count:
                measured = values[:, margin:margin+bundle.output].astype(np.float64)
                p = np.concatenate([p, measured - p.sum(-1, keepdims=True)], -1)
                raw = np.concatenate([raw, measured - raw.sum(-1, keepdims=True)], -1)
            if p.shape[-1] != columns or q.shape[-1] != count:
                raise ValueError('Unexpected model source count.')
            for i, (s, offset, number, _) in enumerate(rows):
                s, offset, number = int(s), int(offset), int(number)
                if s < 0 or s + bundle.window > len(record.power) or offset < 0 or offset + number > bundle.output:
                    raise ValueError('Evaluation plan exceeds a real window/output.')
                a, b = s + margin + offset, s + margin + offset + number
                pp, rr, qq = p[i, offset:offset+number], raw[i, offset:offset+number], q[i, offset:offset+number]
                if mode == 'legacy':
                    sampled.append((a, b, pp, rr, qq))
                else:
                    sums['power'][a:b] += pp
                    sums['raw'][a:b] += rr
                    states[a:b] += qq
                    hits[a:b] += 1
        if mode == 'legacy':
            indices = np.concatenate([np.arange(a, b) for a, b, _, _, _ in sampled])
            power, raw_power, probability = [np.concatenate([row[j] for row in sampled]) for j in (2, 3, 4)]
        else:
            indices = np.flatnonzero(hits)
            power = sums['power'][indices] / hits[indices, None]
            raw_power = sums['raw'][indices] / hits[indices, None]
            probability = states[indices] / hits[indices, None]
        measured = record.power[indices].astype(np.float64)
        truth = (np.concatenate([measured[:, 1:], measured[:, :1]-measured[:, 1:].sum(-1, keepdims=True)], -1)
                 if target_index is None else measured[:, target_index+1:target_index+2])
        values = dict(unix=record.unix[indices], index=indices, truth_W=truth, power_W=power,
                      raw_power_W=raw_power, state_probability=probability,
                      record_id=np.full(len(indices), rid, np.int32))
        for key in fields:
            pieces[key].append(values[key])
    if not pieces['unix']:
        raise ValueError('No evaluation timestamps.')
    arrays = {name: np.concatenate(values) for name, values in pieces.items()}
    probabilities = arrays['state_probability'] if has_state else None
    metrics = summarize(arrays['truth_W'][:, :count], arrays['power_W'][:, :count], probabilities, names,
                        block=experiment.get('sae_block', 1200), threshold_w=experiment.get('state_threshold_W', 15),
                        state_mode=experiment.get('f1_mode', 'power'))
    metrics.update(split=split, coverage_mode=mode, scored_points=len(arrays['unix']),
                   raw_MSE_scaled=float(np.mean(((arrays['raw_power_W'][:, :count]-arrays['truth_W'][:, :count])/bundle.scale)**2)),
                   dataset_manifest_sha256=bundle.manifest_sha256)
    return metrics, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new evaluation directory.')
    model, experiment, checkpoint = read_checkpoint(args.checkpoint, args.device)
    bundle = Bundle(args.data_root, experiment)
    metrics, arrays = predict(model, bundle, args.split, device=args.device, batch_size=args.batch_size,
                             target_index=checkpoint.get('target_index'))
    args.output.mkdir(parents=True)
    write_json(args.output / 'metrics.json', metrics)
    np.savez_compressed(args.output / 'predictions.npz', **arrays)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
