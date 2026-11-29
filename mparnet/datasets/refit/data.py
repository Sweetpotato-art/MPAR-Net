"""Memory-mapped full-window training and chronological, nonduplicating evaluation."""
import json
from pathlib import Path

import numpy as np

from .common import config, sha256


def verify_manifest(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError('Dataset preparation did not complete')
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents or sha256(path) != expected:
            raise ValueError(f'Dataset hash mismatch or unsafe path: {name}')
    return manifest
