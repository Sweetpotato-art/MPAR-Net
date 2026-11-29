"""Protocol, provenance and output helpers."""
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name('six') / 'config.json'
SIX_NAMES = ['dishwasher', 'fridge_freezer', 'microwave', 'washing_machine', 'desktop', 'television']


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def config(path=DEFAULT_CONFIG):
    import pandas as pd
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    if c['sample_seconds'] != 8 or c['scale_W'] != 612 or c['state_threshold_W'] != 15:
        raise ValueError('v1 requires 8 s, scale 612 W and state threshold 15 W for upstream SA parity')
    if c['version'] in ('refit_h18_six_r1_v1', 'refit_h18_six_r2_v1'):
        from .roles.protocol import validate_protocol
        validate_protocol(c)
        expected = [d['name'] for d in c['targets']]
    else:
        if c['version'] != 'refit_h18_six_v1':
            raise ValueError('Only the six-target table-II protocol is supported.')
        expected = SIX_NAMES
    if c['window'] < 2 or [x['name'] for x in c['targets']] != expected:
        raise ValueError('Invalid window or task order')
    specs = c['targets'] + c['backgrounds']
    if len({d['column'] for d in specs}) != len(specs) or len({d['name'] for d in specs}) != len(specs):
        raise ValueError('Target and background devices must be disjoint and unique')
    probabilities = c['sa_probabilities']
    if len(probabilities) != len(expected) or any(not 0 <= p <= 1 for p in probabilities + [c['background_probability']]):
        raise ValueError('One valid SA probability per target is required')
    previous = None
    for split in ('train', 'validation', 'test'):
        start, end = [pd.Timestamp(x, tz='UTC').timestamp() for x in c['splits'][split]]
        if start >= end or (previous is not None and start < previous):
            raise ValueError('Splits must be chronological and disjoint')
        previous = end
    return c


def runs(mask):
    """Half-open runs of True, including array edges."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    return np.stack((np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)), axis=1)


def events(power, params, seconds=8):
    """Candidate episodes with observed quiet guards; call separately per valid segment.

    Parameters: threshold W, permitted off gap seconds, min/max episode seconds.
    Episodes near boundaries are excluded instead of being called complete cycles.
    """
    threshold, gap, minimum, maximum = params
    active = np.flatnonzero(np.asarray(power) > threshold)
    if not len(active):
        return []
    breaks = np.flatnonzero(np.diff(active) * seconds > gap) + 1
    groups = np.split(active, breaks)
    guard = int(np.ceil(gap / seconds))
    result = []
    for g in groups:
        a, b = int(g[0]), int(g[-1]) + 1
        if a < guard or b + guard > len(power):
            continue
        if np.any(power[a-guard:a] > threshold) or np.any(power[b:b+guard] > threshold):
            continue
        if minimum <= (b-a)*seconds <= maximum:
            result.append((a, b))
    return result


def external_root(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('Output root must be an absolute path')
    path = path.resolve()
    if path == REPO or REPO in path.parents:
        raise ValueError('Generated data/results/weights must be outside the source repository')
    return path
