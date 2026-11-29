"""Wrap trusted checkpoints for the models reported in manuscript tables."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
from mparnet.baselines.models import build, SINGLE_METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--target')
    parser.add_argument('--trust-checkpoint', action='store_true')
    args = parser.parse_args()
    if not args.trust_checkpoint:
        parser.error('Only import checkpoints you trust; pickle can execute code.')
    if args.output.exists():
        raise FileExistsError(args.output)
    experiment = json.loads(args.config.read_text('utf-8'))
    method = experiment.get('method', 'mparnet')
    single = method in SINGLE_METHODS
    if single != (args.target is not None):
        parser.error('Specify --target for an independent single-appliance model only.')
    target = None
    if single:
        if args.target not in experiment['targets']:
            parser.error('Target does not belong to the configured dataset.')
        target = experiment['targets'].index(args.target)
    source = torch.load(args.input, map_location='cpu', weights_only=False)
    state = source.get('model_state_dict', source.get('model'))
    if state is None:
        raise ValueError('Expected model_state_dict or model.')
    if single and source.get('appliance', args.target) != args.target:
        raise ValueError('Checkpoint appliance identity differs from --target.')
    if 'target_index' in source and source['target_index'] != target:
        raise ValueError('Checkpoint target index differs from --target.')
    recorded = source.get('experiment')
    if isinstance(recorded, dict):
        for key in ('method', 'dataset', 'targets', 'model', 'output_length'):
            if recorded.get(key) != experiment.get(key):
                raise ValueError(f'Checkpoint experiment differs from the supplied config: {key}')
    model = build(experiment)
    if 'model_config' in source and hasattr(model, 'cfg'):
        if source['model_config'] != asdict(model.cfg):
            raise ValueError('Checkpoint model configuration differs from the supplied config.')
    protocol = source.get('protocol')
    if isinstance(protocol, dict) and 'targets' in protocol:
        targets = [value['name'] if isinstance(value, dict) else value for value in protocol['targets']]
        if targets != experiment['targets']:
            raise ValueError('Checkpoint target identities/order differ from the supplied config.')
    if source.get('dataset', experiment['dataset']) != experiment['dataset']:
        raise ValueError('Checkpoint dataset differs from the supplied config.')
    if set(state) != set(model.state_dict()) and method == 'mat':
        prefixed = {f'network.{name}': value for name, value in state.items()}
        if set(prefixed) == set(model.state_dict()):
            state = prefixed
    model.load_state_dict(state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=state, experiment=experiment, target_index=target,
                    imported_research_checkpoint=True, epoch=source.get('epoch')), args.output)
    print('Saved:', args.output)


if __name__ == '__main__':
    main()

