"""Build UK02 from official extracted files; never download or touch REDD data."""
import argparse
import hashlib
import io
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from ...common import external, runs, sha256, write_json
from .data import PROTOCOL, config, eval_plan, valid_runs, Windows


def read_period(path, start, end):
    """Seek into large chronological text files rather than loading years of mains."""
    with path.open('rb') as f:
        lo, hi = 0, path.stat().st_size
        while hi-lo > 65536:
            mid = (lo+hi)//2
            f.seek(mid)
            f.readline()
            line = f.readline()
            if not line or float(line.split()[0]) >= start:
                hi = mid
            else:
                lo = mid
        f.seek(lo)
        if lo:
            f.readline()
        chunks = []
        while True:
            block = f.read(4*1024*1024)
            if not block:
                break
            block += f.readline()
            lines = block.splitlines()
            if float(lines[0].split()[0]) >= end:
                break
            chunks.append(block)
            if float(lines[-1].split()[0]) >= end:
                break
    if not chunks:
        raise ValueError(f'No raw readings in requested period: {path}')
    arr = pd.read_csv(io.BytesIO(b''.join(chunks)), sep=r'\s+', header=None).to_numpy(np.float64)
    arr = arr[(arr[:, 0] >= start) & (arr[:, 0] < end)]
    if not len(arr) or (np.diff(arr[:, 0]) < 0).any():
        raise ValueError(f'Empty or non-chronological period: {path}')
    return arr


def short_bfill(series, limit):
    """Fill a complete short gap only; do not fill the last 19 bins of a long gap."""
    values = series.to_numpy().copy()
    for a, b in runs(~np.isfinite(values)):
        if b-a <= limit and b < len(values):
            values[a:b] = values[b]
    return values


def episodes(power, valid, threshold, gap):
    found = []
    for a, b in runs(valid):
        active = power[a:b] > threshold
        for l, r in runs(~active):
            if l > 0 and r < len(active) and r-l <= gap:
                active[l:r] = True
        for l, r in runs(active):
            # Do not treat the beginning/end of a recording as a complete episode.
            if l > 0 and r < len(active) and r-l >= 2:
                found.append((int(a+l), int(a+r)))
    return found


def prepare(source, out, protocol=PROTOCOL):
    c = config(protocol)
    source, out = Path(source).resolve(), external(out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite dataset: {out}')
    periods = {}
    for split, d in c['splits'].items():
        a, b = [int(pd.Timestamp(d[k], tz=c['timezone']).timestamp()) for k in ('start', 'end')]
        if b <= a:
            raise ValueError('Empty split dates')
        periods[split] = (d['house'], a, b)
    for x, (h, a, b) in periods.items():
        for y, (k, l, r) in periods.items():
            if x != y and h == k and max(a, l) < min(b, r):
                raise ValueError('Train/validation/test dates overlap')
    out.mkdir(parents=True)
    shutil.copy2(protocol, out/'protocol.json')
    quality, provenance, arrays = {}, {}, {}
    for split, (house, start, end) in periods.items():
        grid = np.arange(start, end, 6, dtype=np.int64)
        cols, audit = [], []
        channels = ['mains.dat']+[f'channel_{k}.dat' for k in c['channels'][str(house)]]
        for fn in channels:
            path = source/f'house_{house}'/fn
            raw = read_period(path, start, end)
            # mains.dat: timestamp, active W, apparent VA, voltage. Use ACTIVE W.
            if fn == 'mains.dat' and raw.shape[1] < 4:
                raise ValueError('Expected official active/apparent/voltage mains.dat')
            duplicate = int((np.diff(raw[:, 0]) == 0).sum())
            series = pd.Series(raw[:, 1], index=raw[:, 0]).groupby(level=0).mean()
            values = series.to_numpy()
            values[~np.isfinite(values) | (values < 0)] = np.nan
            bins = np.floor(series.index.to_numpy()/6).astype(np.int64)*6
            s = pd.Series(values, index=bins).groupby(level=0).mean().reindex(grid)
            v = short_bfill(s, c['short_gap_max_bins'])
            cols.append(v)
            audit.append({'file': f'house_{house}/{fn}', 'raw_rows': len(raw),
                          'raw_file_bytes': path.stat().st_size,
                          'selected_rows_sha256': hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest(),
                          'duplicates_averaged': duplicate, 'missing_bins': int(s.isna().sum()),
                          'filled_bins': int((s.isna() & np.isfinite(v)).sum())})
        power = np.stack(cols, axis=-1).astype(np.float32)
        valid = np.isfinite(power).all(1) & (power >= 0).all(1)
        residual = power[:, 0]-power[:, 1:].sum(1)
        feasible = valid & (residual >= -.00612)
        plan = eval_plan(grid, valid, c['input_length'], c['output_length'])
        array = dict(unix=grid, power_W=power, valid=valid, feasible=feasible, plan=plan)
        arrays[split] = array
        np.savez_compressed(out/f'{split}.npz', **array)
        quality[split] = {'house': house, 'grid_points': len(grid), 'valid_points': int(valid.sum()),
                          'infeasible_budget_points': int((valid & ~feasible).sum()),
                          'evaluated_points': int(plan[:, 2].sum()), 'evaluation_windows': len(plan),
                          'unscored_valid_points_due_to_context': int(valid.sum()-plan[:, 2].sum()),
                          'observed_ON_points': dict(zip(c['targets'], (power[valid, 1:] > 15).sum(0).tolist()))}
        if not len(plan):
            raise ValueError(f'No evaluable context in {split}')
        provenance[split] = audit
    train = arrays['train']
    quality['train']['training_windows'] = len(Windows(train, c))
    pieces, pool_ids, pool_rows, off_groups = [], [], [], []
    for j, name in enumerate(c['targets']):
        p = train['power_W'][:, j+1]
        found = episodes(p, np.isfinite(p) & (p >= 0), c['pool_thresholds_W'][j], c['pool_merge_off_bins'][j])
        if not found:
            raise ValueError(f'No complete training-day SA episodes for {name}; do not borrow validation/test data')
        gaps = []
        for (a, b), (l, _) in zip(found[:-1], found[1:]):
            if np.isfinite(p[b:l]).all():
                gaps.append(l-b)
        off_groups.append(np.asarray(gaps, dtype=np.int64))
        for a, b in found:
            pieces.append(p[a:b].copy())
            pool_ids.append(j)
            pool_rows.append({'appliance': name, 'pool_id': j, 'house': periods['train'][0],
                              'start_unix': int(train['unix'][a]), 'end_unix_exclusive': int(train['unix'][b-1]+6),
                              'points': b-a, 'source_split': 'train'})
    np.savez_compressed(out/'sa_pool.npz', power=np.concatenate(pieces),
                        offsets=np.r_[0, np.cumsum([len(p) for p in pieces])], pool_id=np.asarray(pool_ids),
                        off=np.concatenate(off_groups), off_offsets=np.r_[0, np.cumsum([len(x) for x in off_groups])])
    write_json(out/'sa_sources.json', {'episodes': pool_rows, 'groups': c['targets'],
                                     'counts': {n: pool_ids.count(j) for j, n in enumerate(c['targets'])},
                                     'background_policy': 'Preserve measured residual; no undocumented extra-device pool'})
    write_json(out/'quality.json', quality)
    write_json(out/'provenance.json', {'release': 'UK-DALE April 2017, CC BY 4.0',
                                      'doi': '10.5286/UKERC.EDC.000004', 'sources': provenance,
                                      'assumptions': c['assumptions']})
    write_json(out/'manifest.json', {'complete': True, 'protocol': c['version'],
                                     'files': {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})
    print(f'Prepared {out}\nTraining windows={quality["train"]["training_windows"]}; SA counts=' +
          str({n: pool_ids.count(j) for j, n in enumerate(c['targets'])}), flush=True)
    return quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Official raw/extracted folder containing house_1 and house_2')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    a = p.parse_args()
    prepare(a.source, a.output, a.protocol)


if __name__ == '__main__':
    main()
