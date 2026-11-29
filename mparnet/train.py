"""Portable FP32 training with validation-only checkpoint selection."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import platform
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from .augmentation import Augment
from .common import write_json, sha256
from .data import Bundle
from .evaluate import predict
from .losses import LossConfig, objective
from .model import MPARNet, ModelConfig


PAPER_ABLATIONS = ('C0', 'PA0', 'PA1', 'PA2', 'B1', 'B2', 'B3', 'G1', 'G2', 'G3')


def loss_config(ablation):
    config = LossConfig()
    if ablation in ('PA0', 'PA2'):
        return replace(config, background=0., background_smooth=0., background_edge=0.)
    if ablation == 'B1':
        return replace(config, background_smooth=0., background_edge=0.)
    if ablation == 'B2':
        return replace(config, background=0.)
    if ablation == 'B3':
        return replace(config, smooth_changes=True)
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def run(experiment, data_root, output_root, weights_root, *, seed=1, device='cpu',
        augmentation=True, allow_legacy=False, epochs=None, max_batches=None):
    if seed < 0:
        raise ValueError('Seed must be nonnegative.')
    if epochs is not None and epochs < 1 or max_batches is not None and max_batches < 1:
        raise ValueError('Epoch and batch limits must be positive.')
    seed_everything(seed)
    cfg = experiment['training']
    torch.backends.cuda.matmul.allow_tf32 = cfg.get('allow_tf32', True)
    torch.backends.cudnn.allow_tf32 = cfg.get('allow_tf32', True)
    bundle = Bundle(data_root, experiment)
    variant = experiment['model'].get('ablation', 'C0')
    name = f"{experiment['name']}_{variant}_seed{seed}"
    out, weights = Path(output_root) / name, Path(weights_root) / name
    if out.exists() or weights.exists() or out.resolve() == weights.resolve():
        raise FileExistsError('Use new, separate result and checkpoint directories.')
    out.mkdir(parents=True)
    weights.mkdir(parents=True)
    model = MPARNet(ModelConfig(**experiment['model'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    losses = loss_config(variant)
    total_epochs = epochs or cfg['epochs']
    metadata = dict(experiment=experiment, seed=seed, augmentation=augmentation,
                    legacy_pool_acknowledged=allow_legacy,
                    data_manifest_sha256=bundle.manifest_sha256,
                    smoke_test=bool(max_batches is not None or total_epochs != cfg['epochs']),
                    versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
                    device=str(device), loss=asdict(losses), architecture=model.architecture())
    write_json(out / 'run.json', metadata)
    augment = Augment(data_root, experiment, seed, enabled=augmentation, allow_legacy=allow_legacy)
    if augmentation:
        augment.load()  # Fail before training if provenance/target identities are unsuitable.
    best, best_epoch = float('inf'), None
    for epoch in range(total_epochs):
        number = epoch + 1
        epoch_seed = seed * 100003 + number if experiment['dataset'] == 'refit' else seed + 1000 + number
        generator = torch.Generator().manual_seed(epoch_seed)
        replacement = cfg.get('replacement_batches')
        sampler = RandomSampler(bundle.train, replacement=bool(replacement),
                                num_samples=int(replacement) * cfg['batch_size'] if replacement else None,
                                generator=generator)
        if experiment['dataset'] != 'redd':
            augment.rng = np.random.RandomState(epoch_seed + 10000 if experiment['dataset'] == 'refit'
                                               else seed + 10000 + number)
        loader = DataLoader(bundle.train, batch_size=cfg['batch_size'], sampler=sampler,
                            num_workers=0, collate_fn=augment, drop_last=False,
                            generator=torch.Generator().manual_seed(epoch_seed + 20000 if experiment['dataset'] == 'refit'
                                                                   else seed + 2000 + number))
        model.train()
        total, batches = 0., 0
        for x, y, valid in loader:
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            if experiment['dataset'] == 'redd' and not bool(valid.all()):
                raise ValueError('REDD requires feasible nonnegative budgets at every training sample.')
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss, terms = objective(prediction, x, y, losses, output_length=bundle.output,
                                    valid=valid, scale=bundle.scale,
                                    state_threshold=experiment.get('state_threshold_W', 15))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss.')
            loss.backward()
            bound = cfg.get('gradient_clip_norm')
            torch.nn.utils.clip_grad_norm_(model.parameters(), bound if bound is not None else float('inf'),
                                           error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
        metrics, _ = predict(model, bundle, 'validation', device=device, batch_size=cfg['batch_size'])
        score = metrics['mean']['MAE_W']
        row = dict(epoch=epoch + 1, loss=total / batches, validation_mean_MAE_W=score, batches=batches)
        with (out / 'epochs.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(row, allow_nan=False) + '\n')
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1,
                     experiment=experiment, validation=metrics, run=metadata)
        save_checkpoint(weights / 'last.pt', state)
        if score < best:
            best, best_epoch = score, epoch + 1
            save_checkpoint(weights / 'best.pt', state)
        print(json.dumps(row), flush=True)
    selected = torch.load(weights / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'])
    modes = ('continuous', 'legacy') if experiment['dataset'] == 'redd' else ('continuous',)
    for mode in modes:
        metrics, arrays = predict(model, bundle, 'test', device=device, batch_size=cfg['batch_size'], mode=mode)
        write_json(out / f'test_{mode}.json', metrics)
        np.savez_compressed(out / f'test_{mode}.npz', **arrays)
    write_json(out / 'completed.json', dict(best_epoch=best_epoch, validation_mean_MAE_W=best,
                                          best_checkpoint_sha256=sha256(weights / 'best.pt'), **metadata))
    return out, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--weights-root', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ablation', choices=PAPER_ABLATIONS, default='C0')
    parser.add_argument('--no-augmentation', action='store_true')
    parser.add_argument('--allow-legacy-redd-pool', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--max-batches', type=int, help='Debug only: marks outputs as smoke tests')
    args = parser.parse_args()
    experiment = json.loads(args.config.read_text('utf-8'))
    if args.ablation != 'C0' and experiment['dataset'] != 'redd':
        parser.error('Published ablation configurations are REDD-only.')
    experiment['model']['ablation'] = args.ablation
    for seed in args.seeds:
        run(experiment, args.data_root, args.output_root, args.weights_root,
            seed=seed, device=args.device, augmentation=not args.no_augmentation,
            allow_legacy=args.allow_legacy_redd_pool, epochs=args.epochs, max_batches=args.max_batches)


if __name__ == '__main__':
    main()
