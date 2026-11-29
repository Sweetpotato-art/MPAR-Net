"""Train only the model/dataset/ablation combinations reported in Tables I--IV."""
import argparse
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import random
import platform
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SubsetRandomSampler
from .augmentation import Augment
from .common import write_json, sha256
from .data import Bundle
from .evaluate import predict
from .losses import LossConfig, objective
from .baselines.models import build, mat_objective, single_objective, SINGLE_METHODS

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


def loader_for(bundle, experiment, augment, seed, epoch):
    cfg = experiment['training']
    epoch_seed = seed * 100003 + epoch if bundle.dataset == 'refit' else seed + 1000 + epoch
    replacement = cfg.get('replacement_batches')
    dataset, collate = bundle.train, augment
    if bundle.dataset != 'redd':
        augment.rng = np.random.RandomState(epoch_seed + 10000 if bundle.dataset == 'refit' else seed + 10000 + epoch)
    if experiment.get('method') == 'nilmformer':
        from .baselines.data import CalendarWindows, CalendarAugment
        dataset, collate = CalendarWindows(dataset, experiment), CalendarAugment(augment)
    if experiment.get('sampler_policy') == 'legacy_global':
        return DataLoader(dataset, batch_size=cfg['batch_size'],
                          sampler=SubsetRandomSampler(range(len(dataset))), num_workers=0, collate_fn=collate)
    sampler = RandomSampler(dataset, replacement=bool(replacement),
        num_samples=int(replacement) * cfg['batch_size'] if replacement else None,
        generator=torch.Generator().manual_seed(epoch_seed))
    return DataLoader(dataset, batch_size=cfg['batch_size'], sampler=sampler, num_workers=0,
        collate_fn=collate, generator=torch.Generator().manual_seed(epoch_seed + 20000 if bundle.dataset == 'refit'
                                                                  else seed + 2000 + epoch))


def fit(experiment, bundle, out, weights, *, seed, device, allow_legacy, target_index=None):
    seed_everything(seed)
    cfg, method = experiment['training'], experiment.get('method', 'mparnet')
    augment = Augment(bundle.root, experiment, seed, allow_legacy=allow_legacy)
    augment.load()
    model = build(experiment).to(device)
    optimizer_cls = torch.optim.AdamW if cfg.get('optimizer') == 'AdamW' else torch.optim.Adam
    kwargs = {'lr': cfg['learning_rate']}
    if optimizer_cls is torch.optim.AdamW:
        kwargs['weight_decay'] = 0.
    optimizer = optimizer_cls(model.parameters(), **kwargs)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, eps=1e-7)
                 if cfg.get('scheduler') == 'plateau_raw_mse' else None)
    losses = loss_config(experiment['model'].get('ablation', 'C0'))
    out.mkdir(parents=True)
    weights.mkdir(parents=True)
    metadata = dict(experiment=experiment, seed=seed, method=method, target_index=target_index,
                    legacy_pool_acknowledged=allow_legacy, augmentation=True,
                    data_manifest_sha256=bundle.manifest_sha256,
                    versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
                    device=str(device), parameters=sum(p.numel() for p in model.parameters()))
    if method == 'mparnet':
        metadata.update(loss=asdict(losses), architecture=model.architecture())
    write_json(out / 'run.json', metadata)
    best, best_epoch = float('inf'), None
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total, samples = 0., 0
        for x, y, valid in loader_for(bundle, experiment, augment, seed, epoch):
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            if bundle.dataset == 'redd' and not bool(valid.all()):
                raise ValueError('REDD requires feasible nonnegative budgets at every training sample.')
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            if target_index is not None:
                loss = single_objective(output, x, y, target_index, bundle.output, method)
            elif method == 'mat':
                loss, _ = mat_objective(output, x, y, valid, bundle.output)
            else:
                loss, _ = objective(output, x, y, losses, output_length=bundle.output, valid=valid,
                                    scale=bundle.scale, state_threshold=experiment.get('state_threshold_W', 15))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss.')
            loss.backward()
            bound = cfg.get('gradient_clip_norm')
            torch.nn.utils.clip_grad_norm_(model.parameters(), bound if bound is not None else float('inf'), error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(x)
            samples += len(x)
        metrics, _ = predict(model, bundle, 'validation', device=device,
                             batch_size=cfg['batch_size'], target_index=target_index)
        score = metrics['mean']['MAE_W']
        if scheduler is not None:
            scheduler.step(metrics['raw_MSE_scaled'])
        row = dict(epoch=epoch, loss=total / samples, validation_mean_MAE_W=score,
                   validation_raw_MSE_scaled=metrics['raw_MSE_scaled'], learning_rate=optimizer.param_groups[0]['lr'])
        with (out / 'epochs.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(row, allow_nan=False) + '\n')
        state = dict(model=model.state_dict(), epoch=epoch, experiment=experiment,
                     target_index=target_index, validation=metrics, run=metadata)
        save_checkpoint(weights / 'last.pt', state)
        if score < best:
            best, best_epoch = score, epoch
            save_checkpoint(weights / 'best.pt', state)
        print(json.dumps(dict(method=method, target_index=target_index, **row)), flush=True)
    del optimizer, scheduler, output, loss
    gc.collect()
    selected = torch.load(weights / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'])
    metrics, arrays = predict(model, bundle, 'test', device=device,
                             batch_size=cfg['batch_size'], target_index=target_index)
    write_json(out / 'test.json', metrics)
    np.savez_compressed(out / 'predictions.npz', **arrays)
    if bundle.dataset == 'refit' and experiment['name'].endswith('r0'):
        from .tables import conditional_mae
        write_json(out / 'conditional.json', conditional_mae(bundle, arrays))
    write_json(out / 'completed.json', dict(best_epoch=best_epoch, completed_epochs=cfg['epochs'], validation_mean_MAE_W=best,
                                          best_checkpoint_sha256=sha256(weights / 'best.pt'), **metadata))
    del model, selected
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return metrics


def run(experiment, data_root, output_root, weights_root, *, seed=1, device='cpu', allow_legacy=False):
    if seed not in (1, 2, 3):
        raise ValueError('Manuscript tables use seeds 1, 2 and 3.')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; no implicit CPU fallback.')
    cfg = experiment['training']
    torch.backends.cuda.matmul.allow_tf32 = cfg.get('allow_tf32', True)
    torch.backends.cudnn.allow_tf32 = cfg.get('allow_tf32', True)
    torch.backends.cudnn.benchmark = False
    bundle = Bundle(data_root, experiment)
    variant = experiment['model'].get('ablation', 'C0')
    name = f"{experiment['name']}_{variant}_seed{seed}"
    out, weights = Path(output_root) / name, Path(weights_root) / name
    if out.exists() or weights.exists() or out.resolve() == weights.resolve():
        raise FileExistsError('Use new, separate result and checkpoint directories.')
    Augment(data_root, experiment, seed, allow_legacy=allow_legacy).load()
    method = experiment.get('method', 'mparnet')
    if method in SINGLE_METHODS:
        rows = []
        for index, target in enumerate(bundle.targets):
            metrics = fit(experiment, bundle, out / target, weights / target,
                          seed=seed, device=device, allow_legacy=allow_legacy, target_index=index)
            rows.extend(metrics['appliances'])
        aggregate = dict(appliances=rows, mean={key: float(np.mean([row[key] for row in rows]))
                         if all(row[key] is not None for row in rows) else None for key in ('MAE_W', 'SAE_W', 'F1')},
                         dataset_manifest_sha256=bundle.manifest_sha256)
        write_json(out / 'test.json', aggregate)
        write_json(out / 'completed.json', dict(experiment=experiment, seed=seed, method=method,
                   completed_epochs=cfg['epochs'], data_manifest_sha256=bundle.manifest_sha256, targets=bundle.targets))
    else:
        fit(experiment, bundle, out, weights, seed=seed, device=device, allow_legacy=allow_legacy)
    return out, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--weights-root', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ablation', choices=PAPER_ABLATIONS, default='C0')
    parser.add_argument('--allow-legacy-redd-pool', action='store_true')
    args = parser.parse_args()
    experiment = json.loads(args.config.read_text('utf-8'))
    if args.ablation != 'C0' and (experiment['dataset'] != 'redd' or experiment.get('method', 'mparnet') != 'mparnet'):
        parser.error('Table IV ablations apply only to MPAR-Net on REDD.')
    if experiment['training']['epochs'] != 200 or experiment['training']['batch_size'] != 32:
        parser.error('Use the manuscript configuration: 200 epochs, batch size 32.')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be unique.')
    experiment['model']['ablation'] = args.ablation
    for seed in args.seeds:
        run(experiment, args.data_root, args.output_root, args.weights_root,
            seed=seed, device=args.device, allow_legacy=args.allow_legacy_redd_pool)


if __name__ == '__main__':
    main()

