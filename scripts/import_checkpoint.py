"""Convert a trusted research checkpoint without changing model tensor keys."""
import argparse
import json
from pathlib import Path
import torch
from mparnet.model import MPARNet, ModelConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--trust-checkpoint', action='store_true')
    args = parser.parse_args()
    if not args.trust_checkpoint:
        parser.error('Only import checkpoints you trust; loading pickle can execute code.')
    if args.output.exists():
        raise FileExistsError(args.output)
    experiment = json.loads(args.config.read_text('utf-8'))
    source = torch.load(args.input, map_location='cpu', weights_only=False)
    state = source.get('model_state_dict', source.get('model'))
    if state is None:
        raise ValueError('Expected model_state_dict or model.')
    if 'model_config' in source and source['model_config'] != vars(ModelConfig(**experiment['model'])):
        raise ValueError('Checkpoint architecture differs from the supplied experiment.')
    model = MPARNet(ModelConfig(**experiment['model']))
    model.load_state_dict(state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=state, experiment=experiment,
                    imported_research_checkpoint=True, epoch=source.get('epoch')), args.output)
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
