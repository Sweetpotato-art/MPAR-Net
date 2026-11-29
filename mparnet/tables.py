"""Aggregate manuscript Tables I--IV from completed three-seed runs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .common import write_json


def conditional_mae(bundle, arrays):
    if bundle.dataset != 'refit' or bundle.source_metadata['version'] != 'refit_h18_six_v1':
        raise ValueError('Table III uses REFIT R0 only.')
    if np.any(arrays['record_id'] != 0):
        raise ValueError('REFIT R0 must have one chronological record.')
    meters = np.load(bundle.root / 'test/non_targets.npy', mmap_mode='r')[arrays['index']]
    thresholds = np.asarray([spec['event'][0] for spec in bundle.source_metadata['backgrounds']])
    finite = np.isfinite(meters).all(1) & (meters >= 0).all(1)
    active = (meters > thresholds).any(1)
    groups = {}
    error = np.abs(arrays['power_W']-arrays['truth_W'])
    for name, mask in [('all_off', finite & ~active), ('any_on', finite & active)]:
        if not mask.any():
            raise ValueError(f'Table III condition is empty: {name}')
        groups[name] = dict(points=int(mask.sum()),
            target_MAE_W=float(error[mask, :len(bundle.targets)].mean(0).mean()),
            background_MAE_W=float(error[mask, -1].mean()),
            sample_sha256=hashlib.sha256(arrays['unix'][mask].astype('<i8').tobytes()).hexdigest())
    return groups


def read_run(root, name, variant, seed):
    folder = root / f'{name}_{variant}_seed{seed}'
    complete = json.loads((folder / 'completed.json').read_text('utf-8'))
    if complete['seed'] != seed or complete['experiment']['name'] != name:
        raise ValueError(f'Run identity mismatch: {folder}')
    if complete.get('completed_epochs') != 200 or complete['experiment']['training']['epochs'] != 200:
        raise ValueError(f'Only completed 200-epoch runs belong in manuscript tables: {folder}')
    return folder, complete, json.loads((folder / 'test.json').read_text('utf-8'))


def stats(values):
    a = np.asarray(values, np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('Three finite seed values are required.')
    return dict(mean=float(a.mean()), sample_std=float(a.std(ddof=1)))


def summarize_runs(root, name, variant='C0'):
    runs = [read_run(root, name, variant, seed) for seed in (1, 2, 3)]
    reports = [r[2] for r in runs]
    expected = [row['appliance'] for row in reports[0]['appliances']]
    if any([row['appliance'] for row in r['appliances']] != expected for r in reports):
        raise ValueError('Target identities/order differ across seeds.')
    if len({r[1]['data_manifest_sha256'] for r in runs}) != 1:
        raise ValueError('Dataset hashes differ across seeds.')
    result = dict(name=name, ablation=variant, seeds=[1, 2, 3],
        appliances=[dict(appliance=target, **{metric: stats([r['appliances'][j][metric] for r in reports])
                     for metric in ('MAE_W', 'SAE_W', 'F1')}) for j, target in enumerate(expected)],
        average={metric: stats([r['mean'][metric] for r in reports]) for metric in ('MAE_W', 'SAE_W', 'F1')})
    return result


def collect(root, table):
    methods = ('sgn', 'energformer', 'tsilnet', 'stnilm', 'nilmformer', 'mat', 'mparnet')
    if table == 'I':
        return {dataset: [summarize_runs(root, dataset if method == 'mparnet' else f'{method}_{dataset}')
                           for method in methods] for dataset in ('redd', 'ukdale')}
    if table == 'II':
        result = {}
        for role in ('r0', 'r1', 'r2'):
            mat, mpar = [summarize_runs(root, f'{prefix}refit_{role}') for prefix in ('mat_', '')]
            improvement = {metric: 100*((mpar['average'][metric]['mean']/mat['average'][metric]['mean']-1)
                                       if metric == 'F1' else
                                       (1-mpar['average'][metric]['mean']/mat['average'][metric]['mean']))
                           for metric in ('MAE_W', 'SAE_W', 'F1')}
            result[role] = dict(MAT=mat, MPAR_Net=mpar, relative_improvement_percent=improvement)
        return result
    if table == 'III':
        result = {}
        digests = {}
        for method, name in [('MAT', 'mat_refit_r0'), ('MPAR-Net', 'refit_r0')]:
            rows = []
            for seed in (1, 2, 3):
                folder, _, _ = read_run(root, name, 'C0', seed)
                rows.append(json.loads((folder / 'conditional.json').read_text('utf-8')))
            result[method] = {}
            for group in ('all_off', 'any_on'):
                signatures = {(r[group]['points'], r[group]['sample_sha256']) for r in rows}
                if len(signatures) != 1:
                    raise ValueError('Conditional timestamps differ across seeds.')
                signature = next(iter(signatures))
                if group in digests and digests[group] != signature:
                    raise ValueError('MAT and MPAR-Net use different conditional timestamps.')
                digests[group] = signature
                result[method][group] = dict(points=signature[0], **{
                    metric: stats([r[group][metric] for r in rows]) for metric in ('target_MAE_W', 'background_MAE_W')})
        return result
    if table == 'IV':
        return {variant: summarize_runs(root, 'redd', variant)
                for variant in ('C0', 'PA0', 'PA1', 'PA2', 'B1', 'B2', 'B3', 'G1', 'G2', 'G3')}
    raise ValueError('Choose a manuscript table I, II, III or IV.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--table', choices=('I', 'II', 'III', 'IV'), nargs='+', default=['I', 'II', 'III', 'IV'])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    # Require complete seeds before writing any table; never fill missing runs.
    result = {table: collect(args.results_root, table) for table in args.table}
    write_json(args.output, result)
    print(f'Saved tables {", ".join(args.table)} to {args.output}')


if __name__ == '__main__':
    main()
