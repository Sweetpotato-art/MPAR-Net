"""Explicit physical-device identities and stable output slots for role experiments."""
from copy import deepcopy
import json
from pathlib import Path

COMMON_TARGETS = ['fridge_freezer', 'washing_machine', 'desktop', 'television']
REMOVED = {'R1': 'microwave', 'R2': 'dishwasher'}
VERSIONS = {role: f'refit_h18_six_{role.lower()}_v1' for role in REMOVED}
DATA_NAMES = {role: f'h18_six_{role.lower()}_v1' for role in REMOVED}
R0_CONFIG = Path(__file__).resolve().parents[1]/'six/config.json'


def make_protocol(role):
    if role not in REMOVED:
        raise ValueError(f'Unknown role: {role}')
    cfg = json.loads(R0_CONFIG.read_text(encoding='utf-8'))
    slot = next(i for i, d in enumerate(cfg['targets']) if d['name'] == REMOVED[role])
    old_target = deepcopy(cfg['targets'][slot])
    cfg['targets'][slot] = deepcopy(cfg['backgrounds'][0])
    cfg['backgrounds'][0] = old_target
    cfg.update(version=VERSIONS[role], role=role, common_targets=COMMON_TARGETS.copy(),
               window_policy='Exact R0 starts, evaluation plan and issue mask; no role-specific reselection.',
               sa_policy='Original six-target SA rules, applied to the CURRENT roles; paired methods share draws.')
    # Keep the existing slot probabilities: main fridge .6, every other target .3.
    return cfg


def validate_protocol(cfg):
    role = cfg.get('role')
    expected = make_protocol(role)
    for key in expected:
        if cfg.get(key) != expected[key]:
            raise ValueError(f'{role} protocol mismatch: {key}')
    return role
