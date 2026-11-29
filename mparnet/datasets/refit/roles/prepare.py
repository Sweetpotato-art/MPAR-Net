"""Build independent R1/R2 bundles from verified R0 arrays, without resampling."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from mparnet.datasets.refit.common import config, events, external_root, runs, sha256, write_json
from mparnet.datasets.refit.data import verify_manifest
from .protocol import DATA_NAMES, make_protocol


def used_points(starts, plan, n, length):
    """Union of full training/evaluation inputs, not just emitted test points."""
    starts = np.unique(np.r_[starts, plan[:, 0]])
    if len(starts) and (starts[0] < 0 or starts[-1]+length > n):
        raise ValueError('R0 window out of bounds')
    delta = np.zeros(n+1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts+length, -1)
    return np.cumsum(delta[:-1]) > 0


def reindex_pool(source, cfg, out):
    """Reorder complete episodes AND empirical off durations by physical identity."""
    sources = json.loads((source/'sa_sources.json').read_text(encoding='utf-8'))
    specs = cfg['targets']+cfg['backgrounds']
    original = {d['name']: (i, d) for i, d in enumerate(sources['groups'])}
    if set(original) != {d['name'] for d in specs}:
        raise ValueError('R0 must contain all nine named SA groups')
    pieces, off_pieces, rows, groups = [], [], [], []
    with np.load(source/'sa_pool.npz', allow_pickle=False) as archive:
        # NPZ fields decompress on every lookup; cache once before the episode loop.
        pool = {name: archive[name] for name in archive.files}
        if len(pool['pool_id']) != len(sources['episodes']):
            raise ValueError('SA metadata/array episode count mismatch')
        for new_id, spec in enumerate(specs):
            old_id, group = original[spec['name']]
            if group['column'] != spec['column']:
                raise ValueError('SA physical meter identity mismatch')
            ids = np.flatnonzero(pool['pool_id'] == old_id)
            if len(ids) != group['events'] or not len(ids):
                raise ValueError('Missing or inconsistent SA group')
            groups.append(deepcopy(group))
            for i in ids:
                episode = deepcopy(sources['episodes'][int(i)])
                if (episode['pool_id'] != old_id or episode['name'] != spec['name'] or
                        episode['column'] != spec['column'] or episode['split'] != 'train'):
                    raise ValueError('Incorrect SA episode provenance')
                a, b = pool['offsets'][i:i+2]
                piece = pool['power'][a:b].copy()
                if not len(piece) or not np.isfinite(piece).all() or (piece < 0).any():
                    raise ValueError('Invalid SA waveform')
                episode['pool_id'] = new_id
                rows.append(episode); pieces.append(piece)
            a, b = pool['off_offsets'][old_id:old_id+2]
            off_pieces.append(pool['off'][a:b].copy())
    np.savez_compressed(out/'sa_pool.npz', power=np.concatenate(pieces),
                        offsets=np.r_[0, np.cumsum([len(p) for p in pieces])],
                        pool_id=np.array([r['pool_id'] for r in rows]), off=np.concatenate(off_pieces),
                        off_offsets=np.r_[0, np.cumsum([len(p) for p in off_pieces])])
    write_json(out/'sa_sources.json', {'groups': groups, 'episodes': rows})
    return {d['name']: d['events'] for d in groups}


def prepare(source, output, role):
    source, output = Path(source).resolve(), external_root(output)
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('R0 and new data must be separate sibling directories')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    original_manifest = verify_manifest(source)
    original_hash = sha256(source/'manifest.json')
    old = config(source/'config.json')
    if old['version'] != 'refit_h18_six_v1':
        raise ValueError('Source must be the original R0 six-target bundle')
    cfg = make_protocol(role)
    for key in ('house','splits','sample_seconds','window','scale_W','state_threshold_W',
                'max_forward_fill_bins','max_window_issue_fraction'):
        if cfg[key] != old[key]:
            raise ValueError(f'R0 protocol differs from fixed role protocol: {key}')
    old_quality = json.loads((source/'quality.json').read_text(encoding='utf-8'))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Only this newly created staging directory is cleaned on failure. R0 is read-only.
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}_', dir=output.parent) as temporary:
        stage = Path(temporary)/'bundle'; stage.mkdir()
        write_json(stage/'config.json', cfg)
        train_counts = reindex_pool(source, cfg, stage)
        quality, checks = {}, {}
        for split in ('train','validation','test'):
            src, dst = source/split, stage/split
            dst.mkdir()
            power = np.load(src/'power.npy')
            non_target = np.load(src/'non_targets.npy')
            if power.shape[1] != 7 or non_target.shape != (len(power), 3):
                raise ValueError('R0 must retain six target and three non-target meters')
            by_name = {d['name']: power[:, j+1] for j, d in enumerate(old['targets'])}
            by_name.update({d['name']: non_target[:, j] for j, d in enumerate(old['backgrounds'])})
            arr = np.column_stack([power[:, 0]]+[by_name[d['name']] for d in cfg['targets']])
            bg = np.column_stack([by_name[d['name']] for d in cfg['backgrounds']])
            starts, plan = np.load(src/'train_starts.npy'), np.load(src/'eval_plan.npy')
            used = used_points(starts, plan, len(arr), cfg['window'])
            # Do not silently drop different windows when swapping a target.
            if not (np.isfinite(arr[used]).all() and (arr[used] >= 0).all() and
                    (arr[used, 0] > 0).all() and (arr[used, 1:] <= 4000).all()):
                raise ValueError(f'{split}: new target invalid on an R0 window; shared protocol review required')
            if not (np.isfinite(bg[used]).all() and (bg[used] >= 0).all()):
                raise ValueError(f'{split}: background meters invalid on a shared window')
            np.save(dst/'power.npy', arr); np.save(dst/'non_targets.npy', bg)
            for name in ('train_starts.npy','eval_plan.npy','valid.npy','issues.npy','filled.npy'):
                shutil.copy2(src/name, dst/name)
            valid, issues = np.load(src/'valid.npy'), np.load(src/'issues.npy')
            residual = arr[:, 0].astype(np.float64)-arr[:, 1:].sum(1, dtype=np.float64)
            feasible = valid & (residual >= -.00612)
            np.save(dst/'feasible.npy', feasible)
            scored = np.zeros(len(arr), dtype=bool)
            for s, offset, count in plan:
                scored[s+offset:s+offset+count] = True
            counts = {}
            if split == 'train':
                counts = train_counts
            else:
                for d in cfg['targets']:
                    signal = by_name[d['name']]
                    good = valid & np.isfinite(signal) & (signal >= 0) & (signal <= 4000)
                    counts[d['name']] = sum(
                        issues[a+x:a+y].mean() <= cfg['max_window_issue_fraction']
                        for a,b in runs(good) for x,y in events(signal[a:b],d['event'],cfg['sample_seconds']))
            quality[split] = {**deepcopy(old_quality[split]),
                              'episodes_before_window_filter': {k:int(v) for k,v in counts.items()},
                              'negative_residual_points': int((valid & ~feasible).sum()),
                              'evaluation_negative_residual_points': int((scored & ~feasible).sum()),
                              'background_percentiles_W': {str(q): float(np.percentile(residual[scored],q)) for q in (5,50,95,99)},
                              'non_target_columns': [d['column'] for d in cfg['backgrounds']],
                              'window_policy': cfg['window_policy']}
            checks[split] = dict(mains_equal_R0=bool(np.array_equal(arr[:,0],power[:,0],equal_nan=True)),
                                 common_targets_equal_R0=all(np.array_equal(arr[:,1+j],by_name[d['name']],equal_nan=True)
                                                            for j,d in enumerate(cfg['targets']) if d['name'] in cfg['common_targets']),
                                 train_starts_sha256=sha256(dst/'train_starts.npy'),
                                 eval_plan_sha256=sha256(dst/'eval_plan.npy'),
                                 all_new_inputs_valid=True)
            print(role, split, 'windows=',len(starts),'eval points=',int(scored.sum()),flush=True)
        write_json(stage/'quality.json', quality)
        provenance = dict(role=role, R0_manifest_sha256=original_hash,
                          targets=[d['name'] for d in cfg['targets']], backgrounds=[d['name'] for d in cfg['backgrounds']],
                          common_targets=cfg['common_targets'], checks=checks,
                          SA='Same train-only waveforms and off durations; identities reordered, CURRENT role controls replacement/injection.',
                          mask='R0 Issues/valid/window selection locked; current-role feasibility recalculated during training.',
                          source_measurements_modified=False)
        write_json(stage/'role_audit.json', provenance)
        lines = [f'# {role} REFIT 家庭18数据验收','',
                 '由已校验的 R0 数据重组；总功率和取窗不变，未训练模型。',
                 '- 目标：'+', '.join(provenance['targets']), '- 已记录的非目标设备：'+', '.join(provenance['backgrounds']),
                 '- 背景监督：原总表减当前六目标之和，保留测量差异。',
                 '- SA素材仍只来自原训练日期；当前六目标同步替换输入与标签，当前背景只加到输入。',
                 '- 四个共同目标独立汇总；选模仍使用本组六目标平均MAE。',
                 '- 输入有效性与取窗继承R0；不按本组成绩挑选日期或删除负背景测试点。']
        (stage/'result.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        files = {p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        write_json(stage/'manifest.json',dict(complete=True,source=original_manifest['source'],
                   source_sha256=original_manifest['source_sha256'],files=files,protocol=cfg['version'],model_training=False,
                   parent_dataset=str(source),parent_manifest_sha256=original_hash))
        verify_manifest(stage)
        if sha256(source/'manifest.json') != original_hash:
            raise ValueError('R0 manifest changed during preparation')
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print('Prepared:',output,flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--roles',nargs='+',choices=('R1','R2'),default=['R1','R2'])
    args = parser.parse_args()
    for role in args.roles:
        prepare(args.source,args.output_root/DATA_NAMES[role],role)


if __name__ == '__main__':
    main()
