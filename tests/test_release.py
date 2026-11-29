"""Behavior checks for allocation, supervision, timestamp coverage and CLI workflow."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import pickle
import pandas as pd
from types import SimpleNamespace
import numpy as np
import torch
from mparnet import MPARNet, ModelConfig
from mparnet.augmentation import Augment
from mparnet.common import sha256, write_json
from mparnet.data import Bundle, Record, full_plan
from mparnet.datasets.ukdale.data import eval_plan
from mparnet.datasets.refit.prepare import window_indices
from mparnet.datasets.refit.roles.protocol import make_protocol
from mparnet.datasets.redd import convert
from mparnet.evaluate import predict, read_checkpoint
from mparnet.infer import reconstruct
from mparnet.losses import objective, LossConfig
from mparnet.metrics import summarize
from mparnet.train import run, loss_config

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]


def synthetic_bundle(root):
    cfg = json.loads((ROOT / 'configs/redd.json').read_text('utf-8'))
    cfg['name'] = 'synthetic'
    cfg['model'].update(window=32, width=16, heads=4, dropout=0.)
    cfg['output_length'] = 32
    cfg['training'].update(batch_size=2)
    cfg['sae_block'] = 12
    root.mkdir()
    parts = {}
    for i, split in enumerate(('train', 'validation', 'test')):
        rng = np.random.RandomState(i)
        y = rng.uniform(0, 50, (70, 4))
        mains = y.sum(1) + rng.uniform(10, 20, 70)
        name = f'{split}.npz'
        np.savez_compressed(root / name, power_W=np.c_[mains, y], unix=np.arange(70)*3+i*1000)
        parts[split] = [name]
    write_json(root / 'manifest.json', dict(complete=True, parts=parts,
        files={p.name: sha256(p) for p in root.iterdir()}))
    return cfg


class ReleaseTests(unittest.TestCase):
    def test_redd_converter_preserves_measurements_and_requires_trust(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'raw'
            source.mkdir()
            columns = ['main', 'dish washer', 'fridge', 'microwave', 'washer dryer']
            for i, split in enumerate(('train', 'val', 'test')):
                frame = pd.DataFrame(np.tile([100., 10., 20., 15., 30.], (864, 1)), columns=columns,
                                     index=pd.date_range(f'2011-05-{20+i}', periods=864, freq='3s'))
                with (source / f'{split}_small.pkl').open('wb') as stream:
                    pickle.dump([frame], stream)
            with self.assertRaisesRegex(ValueError, 'trust-pickle'):
                convert(source, folder / 'data')
            convert(source, folder / 'data', trust_pickle=True)
            cfg = json.loads((ROOT / 'configs/redd.json').read_text())
            bundle = Bundle(folder / 'data', cfg)
            np.testing.assert_array_equal(bundle.records['train'][0].power[0], [100, 10, 20, 15, 30])
            self.assertEqual(len(bundle.train), 1)

    def test_allocation_at_all_scales_and_ablation_semantics(self):
        x = torch.rand(2, 32, 1)
        for variant in ('C0', 'PA0', 'PA1', 'PA2', 'B1', 'B2', 'B3', 'G1', 'G2', 'G3'):
            model = MPARNet(ModelConfig(window=32, width=16, dropout=0., ablation=variant)).eval()
            with torch.no_grad():
                out = model(x)
            for stage in out['stages']:
                self.assertTrue(torch.isfinite(stage['power']).all())
                self.assertTrue((stage['power'] >= 0).all())
                self.assertEqual(stage['power'].shape[-1], 4 if variant == 'PA0' else 5)
                if variant not in ('PA0', 'PA1'):
                    pooled = torch.nn.functional.adaptive_avg_pool1d(x.transpose(1, 2), stage['power'].shape[1])[:, 0]
                    torch.testing.assert_close(stage['power'].sum(-1), pooled)
            y = x.repeat(1, 1, 4) / 8
            loss, _ = objective(out, x, y, loss_config(variant))
            self.assertTrue(torch.isfinite(loss))

    def test_paper_parameter_counts(self):
        for window, count, expected in ((864, 4, 1897691), (464, 5, 2215329), (864, 6, 2588519)):
            model = MPARNet(ModelConfig(window=window, appliances=count))
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)

    def test_infeasible_mask_and_empty_interval_are_finite(self):
        x = torch.full((2, 32, 1), .5)
        y = torch.full((2, 32, 4), 1.)
        model = MPARNet(ModelConfig(window=32, width=16, dropout=0.))
        output = model(x)
        loss, terms = objective(output, x, y)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_metrics_signed_block_cancellation_and_state_ties(self):
        truth = np.full((5, 1), 20.)
        pred = np.array([[10.], [30.], [10.], [30.], [1000.]])
        scores = summarize(truth, pred, np.full((5, 1), .5), ['target'], block=2)
        self.assertEqual(scores['mean']['SAE_W'], 0.)
        self.assertEqual(scores['appliances'][0]['F1_state'], 0.)
        self.assertGreater(scores['mean']['MAE_W'], 190.)

    def test_uk_and_refit_plans_do_not_duplicate_timestamps(self):
        for n in (64, 65, 95, 96, 99):
            uk = eval_plan(np.arange(n)*6, np.ones(n, bool), 32, 8)
            covered = []
            for start, offset, count, _ in uk:
                covered.extend(range(start+12+offset, start+12+offset+count))
            self.assertEqual(covered, list(range(12, n-12)))
            _, refit = window_indices(np.ones(n, bool), np.zeros(n, bool), 32, .05)
            covered = [i for s, off, count in refit for i in range(s+off, s+off+count)]
            self.assertEqual(covered, list(range(n)))

    def test_role_partitions_keep_common_targets_and_splits(self):
        r1, r2 = make_protocol('R1'), make_protocol('R2')
        self.assertEqual(r1['splits'], r2['splits'])
        self.assertEqual(r1['targets'][2]['name'], 'garage_fridge')
        self.assertEqual(r2['targets'][0]['name'], 'garage_fridge')
        self.assertEqual([x['name'] for x in r1['backgrounds']][0], 'microwave')
        self.assertEqual([x['name'] for x in r2['backgrounds']][0], 'dishwasher')

    def test_timestamp_coverage_checkpoint_and_aggregate_only_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            cfg = synthetic_bundle(folder / 'data')
            bundle = Bundle(folder / 'data', cfg)
            model = MPARNet(ModelConfig(**cfg['model'])).eval()
            metrics, arrays = predict(model, bundle)
            self.assertEqual(metrics['scored_points'], 70)
            self.assertEqual(len(np.unique(arrays['unix'])), 70)
            legacy, sampled = predict(model, bundle, mode='legacy')
            self.assertEqual(legacy['scored_points'], 64)
            measured = bundle.records['validation'][0].power[:, 0]
            np.testing.assert_allclose(arrays['power_W'].sum(-1), measured, rtol=2e-6)
            estimate = reconstruct(model, measured, cfg)
            self.assertTrue(estimate['covered'].all())
            np.testing.assert_allclose(estimate['power_W'].sum(-1), measured, rtol=2e-6)
            results, weights = run(cfg, folder / 'data', folder / 'results', folder / 'weights',
                                   augmentation=False, epochs=1, max_batches=1)
            self.assertTrue((weights / 'best.pt').exists())
            self.assertTrue((results / 'test_legacy.json').exists())
            self.assertTrue(json.loads((results / 'completed.json').read_text())['smoke_test'])
            loaded, experiment, saved = read_checkpoint(weights / 'best.pt')
            metrics, _ = predict(loaded, Bundle(folder / 'data', experiment), 'test')
            self.assertTrue(np.isfinite(metrics['mean']['MAE_W']))

    def test_legacy_augmentation_requires_explicit_acknowledgment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            cfg = json.loads((ROOT / 'configs/redd.json').read_text())
            write_json(path / 'sa_sources.json', dict(groups=cfg['targets'], historical_validation_overlap=True))
            with self.assertRaisesRegex(ValueError, 'overlaps validation'):
                Augment(path, cfg, 1).load()


if __name__ == '__main__':
    unittest.main()
