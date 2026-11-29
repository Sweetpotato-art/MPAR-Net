"""Prepare one-house REFIT chronological data and training-only upstream-SA pools."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import config, DEFAULT_CONFIG, events, external_root, runs, sha256, write_json


def resample(frame, start, end, columns, cfg):
    """Resample each split independently. Never forward-fill across a split boundary."""
    seconds = cfg['sample_seconds']
    frame = frame[(frame.index >= start) & (frame.index < end)]
    grid = pd.date_range(start, end, freq=f'{seconds}s', inclusive='left')
    averaged = frame[columns].resample(f'{seconds}s', origin='epoch').mean().reindex(grid)
    observed = frame['Issues'].resample(f'{seconds}s', origin='epoch').count().reindex(grid, fill_value=0) > 0
    issues = frame['Issues'].resample(f'{seconds}s', origin='epoch').max().reindex(grid)
    # Only entirely short missing runs are filled. Do NOT fill the beginning of a long outage.
    fill = np.zeros(len(grid), dtype=bool)
    for a, b in runs(~observed.to_numpy()):
        if a > 0 and b < len(grid) and b-a <= cfg['max_forward_fill_bins']:
            fill[a:b] = True
    ffilled = averaged.ffill(limit=cfg['max_forward_fill_bins'])
    averaged.loc[fill] = ffilled.loc[fill]
    issues.loc[fill] = issues.ffill(limit=cfg['max_forward_fill_bins']).loc[fill]
    return averaged, issues.fillna(1).to_numpy() != 0, fill


def window_indices(valid, issues, length, max_fraction):
    prefix = np.r_[0, np.cumsum(issues, dtype=np.int64)]
    train, evaluation = [], []
    for a, b in runs(valid):
        if b-a < length:
            continue
        starts = np.arange(a, b-length+1, dtype=np.int64)
        good = (prefix[starts+length]-prefix[starts]) <= max_fraction*length
        train.append(starts[good])
        # Tail gets a full real input window. Emit each timestamp at most once.
        candidates = list(range(int(a), int(b)-length+1, length))
        tail = int(b)-length
        if candidates[-1] != tail:
            candidates.append(tail)
        emitted_end = int(a)
        for s in candidates:
            if prefix[s+length]-prefix[s] > max_fraction*length:
                continue
            offset = max(0, emitted_end-s)
            if offset < length:
                evaluation.append((s, offset, length-offset))
                emitted_end = s+length
    return (np.concatenate(train) if train else np.empty(0, dtype=np.int64),
            np.asarray(evaluation, dtype=np.int64).reshape(-1, 3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, required=True, help='REFIT/raw/extracted')
    p.add_argument('--output', type=Path, required=True, help='New processed dataset directory')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = p.parse_args()
    cfg = config(args.config)
    out = external_root(args.output)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}; choose a new data version')
    source = args.raw_root / f'CLEAN_House{cfg["house"]}.csv'
    specs = cfg['targets'] + cfg['backgrounds']
    columns = ['Aggregate'] + [d['column'] for d in specs]
    print('Reading', source, flush=True)
    frame = pd.read_csv(source, usecols=['Unix', 'Issues'] + columns)
    if not np.all(np.diff(frame.Unix.to_numpy()) > 0):
        raise ValueError('Source timestamps must be unique and strictly increasing')
    frame.index = pd.to_datetime(frame.pop('Unix'), unit='s', utc=True)
    out.mkdir(parents=True)
    write_json(out / 'config.json', cfg)
    summary, pool_rows, pool_arrays, off_arrays = {}, [], [], []
    target_columns = [d['column'] for d in cfg['targets']]
    train_pool_counts = []
    for split, bounds in cfg['splits'].items():
        start, end = [pd.Timestamp(x, tz='UTC') for x in bounds]
        data, issue, filled = resample(frame, start, end, columns, cfg)
        arr = data[['Aggregate'] + target_columns].to_numpy(dtype=np.float32)
        valid = np.isfinite(arr).all(axis=1) & (arr >= 0).all(axis=1) & (arr[:, 0] > 0) & (arr[:, 1:] <= 4000).all(axis=1)
        # Source Issues is global to all submeters. Also identify a target-only inconsistency.
        residual_bad = arr[:, 1:].sum(axis=1) > arr[:, 0] + np.maximum(50, .05*arr[:, 0])
        issue = issue | residual_bad
        starts, plan = window_indices(valid, issue, cfg['window'], cfg['max_window_issue_fraction'])
        if not len(starts) or not len(plan):
            raise ValueError(f'{split}: no usable windows; inspect data quality before training')
        folder = out / split
        folder.mkdir()
        np.save(folder / 'power.npy', arr)
        np.save(folder / 'train_starts.npy', starts)
        np.save(folder / 'eval_plan.npy', plan)
        np.save(folder / 'valid.npy', valid)
        np.save(folder / 'issues.npy', issue)
        np.save(folder / 'filled.npy', filled)
        if len(cfg['targets']) == 6:
            # Retain measured non-target traces for audit only, never model inputs.
            non_targets = data[[d['column'] for d in cfg['backgrounds']]].to_numpy(dtype=np.float32)
            np.save(folder / 'non_targets.npy', non_targets)
        event_counts = {}
        for d in (specs if split == 'train' else cfg['targets']):
            power = data[d['column']].to_numpy(dtype=np.float32)
            device_valid = valid & np.isfinite(power) & (power >= 0) & (power <= 4000)
            found, gaps = [], []
            for a, b in runs(device_valid):
                local = events(power[a:b], d['event'], cfg['sample_seconds'])
                kept = [(int(a+x), int(a+y)) for x, y in local if issue[a+x:a+y].mean() <= cfg['max_window_issue_fraction']]
                found.extend(kept)
                # Estimate gaps only between adjacent identified episodes, not across rejected events/outages.
                for (x, y), (z, _) in zip(local, local[1:]):
                    if (int(a+x), int(a+y)) in kept and not issue[a+y:a+z].any():
                        gaps.append(z-y)
            event_counts[d['name']] = len(found)
            if split == 'train':
                if not found and d in cfg['targets']:
                    raise ValueError(f'No complete training episodes for {d["name"]}; cannot construct SA pool')
                if not found:
                    continue  # Unusable background types are explicitly omitted in the manifest.
                pool_id = len(train_pool_counts)
                train_pool_counts.append({'name': d['name'], 'column': d['column'], 'events': len(found)})
                off_arrays.append(np.asarray(gaps, dtype=np.int64))
                for a, b in found:
                    pool_arrays.append(power[a:b].copy())
                    pool_rows.append({'pool_id': pool_id, 'name': d['name'], 'column': d['column'],
                                      'split': 'train', 'start_index': a, 'end_index': b,
                                      'start_unix': int(start.timestamp()) + a*cfg['sample_seconds'],
                                      'end_unix': int(start.timestamp()) + b*cfg['sample_seconds']})
        summary[split] = {'start': str(start), 'end_exclusive': str(end), 'grid_points': len(arr),
                          'valid_points': int(valid.sum()), 'short_filled_points': int(filled.sum()),
                          'issue_points': int(issue.sum()), 'candidate_train_windows': len(starts),
                          'evaluation_windows': len(plan), 'evaluation_points': int(plan[:, 2].sum()),
                          'evaluation_days': float(plan[:, 2].sum()*cfg['sample_seconds']/86400),
                          'episodes_before_window_filter': event_counts}
        if len(cfg['targets']) == 6:
            residual = arr[:, 0].astype(np.float64)-arr[:, 1:].sum(1, dtype=np.float64)
            feasible = valid & (residual >= -.00612)
            np.save(folder / 'feasible.npy', feasible)
            scored = np.zeros(len(arr), bool)
            for s, offset, count in plan:
                scored[s+offset:s+offset+count] = True
            summary[split].update(
                negative_residual_points=int((valid & ~feasible).sum()),
                evaluation_negative_residual_points=int((scored & ~feasible).sum()),
                background_percentiles_W={str(q): float(np.percentile(residual[scored], q)) for q in (5, 50, 95, 99)},
                non_target_columns=[d['column'] for d in cfg['backgrounds']])
        print(split, summary[split], flush=True)
    # Arrays instead of pickle: pools carry explicit identity/date provenance and no executable objects.
    offsets = np.r_[0, np.cumsum([len(x) for x in pool_arrays])]
    off_offsets = np.r_[0, np.cumsum([len(x) for x in off_arrays])]
    np.savez_compressed(out / 'sa_pool.npz', power=np.concatenate(pool_arrays), offsets=offsets,
                        pool_id=np.array([r['pool_id'] for r in pool_rows]),
                        off=np.concatenate(off_arrays), off_offsets=off_offsets)
    write_json(out / 'sa_sources.json', {'groups': train_pool_counts, 'episodes': pool_rows})
    write_json(out / 'quality.json', summary)
    lines = ['# REFIT 家庭18数据验收', '', '日期按UTC，结束日期不包含在内。未训练模型。', '',
             '| 分组 | 可评估天数 | ' + ' | '.join(d['name'] for d in cfg['targets']) + ' |',
             '|---|---:|' + '---:|'*len(cfg['targets'])]
    for split, q in summary.items():
        counts = q['episodes_before_window_filter']
        lines.append(f'| {split} | {q["evaluation_days"]:.2f} | ' + ' | '.join(str(counts[d['name']]) for d in cfg['targets']) + ' |')
    lines += ['', '运行片段数在窗口筛选之前统计，不等于完整可评估事件数。',
              '官方清洗数据已填补部分缺失，零值来源不能完全恢复；时间覆盖不是原始观测完整率。',
              '品牌/型号不明和未登记换机风险仍存在；这是探索性协议。',
              f'标签对应指定{len(cfg["targets"])}个设备；其余设备不设独立输出。背景为总表减目标分表之和，包含测量差异。',
              'SA所有目标/背景片段及关闭时长只来自训练日期。']
    (out / 'result.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    files = {str(p.relative_to(out)).replace('\\', '/'): sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out / 'manifest.json', {'complete': True, 'source': str(source.resolve()),
                                      'source_sha256': sha256(source), 'files': files,
                                      'protocol': cfg['version'], 'model_training': False})
    print('Prepared:', out, flush=True)


if __name__ == '__main__':
    main()
