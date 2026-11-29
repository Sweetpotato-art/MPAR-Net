"""Convert a TRUSTED local REDD archive; this does not reconstruct split provenance."""
import argparse
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from ..common import external, sha256, write_json

COLUMNS = ['main', 'dish washer', 'fridge', 'microwave', 'washer dryer']
TARGETS = ['dishwasher', 'fridge', 'microwave', 'washer_dryer']


def load_trusted(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def legacy_pool(source, destination):
    targets = load_trusted(source / 'REDD_pool.pkl')
    extra = load_trusted(source / 'poolx.pkl')
    pools = targets + extra
    off = load_trusted(source / 'offduration.pkl')
    durations = [[v for house in off for v in house[i]] for i in range(len(off[0]))]
    # The inherited array has more duration columns than target pools. Preserve
    # the indices actually consumed by utils.sigGen, without guessing identities.
    durations = (durations + [[] for _ in extra])[:len(pools)]
    if len(durations) != len(pools):
        raise ValueError('Legacy off-duration mapping is shorter than its source pools.')
    values, group_ids, house_ids = [], [], []
    for j, houses in enumerate(pools):
        for h, episodes in enumerate(houses):
            if not episodes:
                raise ValueError('Empty source-house pool cannot preserve the legacy draw policy.')
            for episode in episodes:
                array = np.asarray(episode).reshape(-1)
                if not len(array) or not np.isfinite(array).all() or (array < 0).any():
                    raise ValueError('Invalid legacy event.')
                values.append(array)
                group_ids.append(j)
                house_ids.append(h)
    off_arrays = [np.asarray(v, np.int64) for v in durations]
    np.savez_compressed(destination / 'sa_pool.npz', power=np.concatenate(values),
                        offsets=np.r_[0, np.cumsum([len(a) for a in values])],
                        pool_id=np.asarray(group_ids), house_id=np.asarray(house_ids),
                        off=np.concatenate(off_arrays),
                        off_offsets=np.r_[0, np.cumsum([len(a) for a in off_arrays])])
    write_json(destination / 'sa_sources.json', {
        'groups': TARGETS + [f'legacy_non_target_{i}' for i in range(len(pools) - 4)],
        'historical_validation_overlap': True,
        'off_duration_policy': 'Preserve the first len(target+extra pools) groups of the original sigGen mapping.',
        'provenance': 'Imported legacy archive; at least 60 source events overlap the validation interval. '
                      'Actual historical draws were not logged; test-house absence is not established.',
        'source_sha256': {name: sha256(source / name) for name in ('REDD_pool.pkl', 'poolx.pkl', 'offduration.pkl')}})


def convert(source, destination, *, trust_pickle=False, include_legacy_pools=False):
    if not trust_pickle:
        raise ValueError('Pickle can execute code. Only convert your trusted archive with --trust-pickle.')
    source, destination = Path(source).resolve(), external(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    parts, provenance = {}, {}
    for old, split in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
        path = source / f'{old}_small.pkl'
        frames = load_trusted(path)
        if not isinstance(frames, list) or not frames:
            raise ValueError('Expected a nonempty list of timestamped data frames.')
        parts[split] = []
        for i, frame in enumerate(frames):
            if not isinstance(frame, pd.DataFrame) or list(frame.columns) != COLUMNS or len(frame) < 864:
                raise ValueError(f'{path.name}: expected columns {COLUMNS} and at least 864 real samples.')
            power = frame.to_numpy(dtype=np.float64)
            unix = frame.index.asi8 // 1_000_000_000
            if np.any(np.diff(frame.index.asi8) != 3_000_000_000):
                raise ValueError('REDD segments must be contiguous 3-second grids.')
            if not np.isfinite(power).all() or (power < 0).any() or (power[:, 0] - power[:, 1:].sum(1)).min() < -1e-5:
                raise ValueError('Invalid or infeasible power readings; review source alignment.')
            name = f'{split}_{i:02d}.npz'
            np.savez_compressed(destination / name, power_W=power, unix=unix)
            parts[split].append(name)
        provenance[path.name] = sha256(path)
    if include_legacy_pools:
        legacy_pool(source, destination)
    files = {p.name: sha256(p) for p in sorted(destination.iterdir()) if p.is_file()}
    write_json(destination / 'manifest.json', dict(complete=True, dataset='redd', parts=parts,
        files=files, source_sha256=provenance,
        split_provenance='Supplied historical splits preserved. Timestamp checks do not establish household identity.',
        legacy_pools_included=include_legacy_pools))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trust-pickle', action='store_true')
    parser.add_argument('--include-legacy-pools', action='store_true', help='Diagnostic reproduction only; known validation overlap')
    args = parser.parse_args()
    print(convert(args.source, args.output, trust_pickle=args.trust_pickle,
                  include_legacy_pools=args.include_legacy_pools))


if __name__ == '__main__':
    main()
