"""Reconstruct targets from aggregate-only NPZ input (no appliance labels)."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .data import full_plan
from .evaluate import read_checkpoint


@torch.inference_mode()
def reconstruct(model, mains, experiment, *, device='cpu', batch_size=32):
    mains = np.asarray(mains)
    if mains.ndim != 1 or not np.isfinite(mains).all() or (mains < 0).any():
        raise ValueError('mains_W must be a finite nonnegative one-dimensional array.')
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    window, output = experiment['model']['window'], experiment['output_length']
    margin = (window - output) // 2
    if len(mains) < window:
        raise ValueError('At least one full real input window is required; no padding is fabricated.')
    starts = list(range(0, len(mains) - window + 1, output))
    if starts[-1] != len(mains) - window:
        starts.append(len(mains) - window)
    count = len(experiment['targets'])
    power = np.zeros((len(mains), count + 1), np.float64)
    state = np.zeros((len(mains), count), np.float64)
    hits = np.zeros(len(mains), np.int64)
    model.eval()
    for first in range(0, len(starts), batch_size):
        batch = starts[first:first+batch_size]
        x = np.stack([mains[s:s+window, None] for s in batch])
        x = torch.as_tensor(x / experiment.get('scale_W', 612), dtype=torch.float32, device=device)
        prediction = model(x)
        p = prediction['power'][:, margin:margin+output].cpu().numpy().astype(np.float64) * experiment.get('scale_W', 612)
        q = prediction['state'][:, margin:margin+output].cpu().numpy()
        if p.shape[-1] == count:
            measured = x[:, margin:margin+output].cpu().numpy() * experiment.get('scale_W', 612)
            p = np.concatenate([p, measured - p.sum(-1, keepdims=True)], axis=-1)
        for s, pp, qq in zip(batch, p, q):
            span = slice(s+margin, s+margin+output)
            power[span] += pp
            state[span] += qq
            hits[span] += 1
    valid = hits > 0
    power[valid] /= hits[valid, None]
    state[valid] /= hits[valid, None]
    power[~valid], state[~valid] = np.nan, np.nan
    return dict(power_W=power, state_probability=state, covered=valid,
                sources=np.asarray(experiment['targets'] + ['background']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True, help='NPZ: mains_W, optional unix')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model, experiment, _ = read_checkpoint(args.checkpoint, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        arrays = reconstruct(model, data['mains_W'], experiment, device=args.device, batch_size=args.batch_size)
        if 'unix' in data:
            unix = data['unix']
            if unix.shape != data['mains_W'].shape or np.any(np.diff(unix) != experiment['sample_seconds']):
                raise ValueError('unix must be a contiguous grid at the configured sampling interval.')
            arrays['unix'] = unix.copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f'Saved {int(arrays["covered"].sum())} covered timestamps to {args.output}')


if __name__ == '__main__':
    main()
