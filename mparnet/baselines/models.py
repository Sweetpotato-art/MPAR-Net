"""Only the six baseline architectures reported in manuscript Table I."""
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .sgn import SGNConfig, SGNConv
from .comparison.model import Config as ComparisonConfig, Model as ComparisonModel
from .nilmformer.model import Config as NILMFormerConfig, NILMFormer
from .mat_reference import MATconv
from .mat_shared import OriginalMAT

SINGLE_METHODS = ('sgn', 'energformer', 'tsilnet', 'stnilm', 'nilmformer')
METHODS = ('mparnet', 'mat') + SINGLE_METHODS


class MAT(nn.Module):
    def __init__(self, experiment):
        super().__init__()
        self.reference_redd = experiment['dataset'] == 'redd'
        if self.reference_redd:
            cfg = SimpleNamespace(hidden=32, dropout=.1, input_size=experiment['model']['window'])
            self.network = MATconv(cfg)
            # Formal MAT REDD execution used the legacy attention path.
        else:
            self.network = OriginalMAT(appliances=len(experiment['targets']), hidden=32, dropout=.1)

    def forward(self, x):
        out = self.network(x)
        return {'power': out[0], 'state': out[1]} if self.reference_redd else out


def build(experiment):
    method = experiment.get('method', 'mparnet')
    window, output = experiment['model']['window'], experiment['output_length']
    if method == 'mparnet':
        from ..model import MPARNet, ModelConfig
        return MPARNet(ModelConfig(**experiment['model']))
    if method == 'mat':
        return MAT(experiment)
    if method == 'sgn':
        return SGNConv(SGNConfig(window, output))
    if method == 'nilmformer':
        return NILMFormer(NILMFormerConfig(window, output, attention='sdpa'))
    if method in ('energformer', 'tsilnet', 'stnilm'):
        return ComparisonModel(ComparisonConfig(method, window, output, kernel='efficient'))
    raise ValueError('Unknown table-I model.')


def mat_objective(output, x, y, valid, length):
    from ..losses import center, masked_mean
    power = center(output['power'], length)
    state = center(output['state'], length)
    x, y = center(x[..., :1], length), center(y, length)
    mask = center(valid.unsqueeze(-1), length)[..., 0] & (x[..., 0] - y.sum(-1) >= -1e-5)
    mse = masked_mean((power-y).square(), mask)
    bce = masked_mean(F.binary_cross_entropy(state, (y > 15/612).float(), reduction='none'), mask)
    return mse+bce, {'appliance': mse, 'state': bce}


def single_objective(output, x, y, target_index, length, method):
    from ..losses import center
    truth = center(y, length)
    residual = center(x[..., :1], length) - truth.sum(-1, keepdim=True)
    mask = residual >= -1e-5
    target = truth[..., target_index:target_index+1]
    if not mask.any():
        raise ValueError('No feasible single-appliance training samples.')
    if method == 'sgn':
        from .sgn import objective
        return objective(output, target, mask)
    mse = (output['power']-target).square()[mask].mean()
    router = output.get('router_loss')
    return mse if router is None else mse + .1*router
