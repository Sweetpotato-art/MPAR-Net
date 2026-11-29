# MPAR-Net

**Measured-power-guided allocation and reconstruction network** for multi-appliance non-intrusive load monitoring.

MPAR-Net distributes measured aggregate power among target appliances and an explicit background using normalized nonnegative source shares. Global–local temporal blocks and a coarse-to-fine decoder reconstruct source traces. During training, residual magnitude and interval-specific background objectives guide attribution; inference uses aggregate power only.

This is the public implementation accompanying the research manuscript **“MPAR-Net: Background-Aware Multi-Appliance Non-Intrusive Load Monitoring Under Domain Shifts.”** No publication or acceptance status is implied.

## Release scope

- Model, multiscale losses, aggregate-only inference, checkpoint import and evaluation.
- REDD, UK-DALE and REFIT R0/R1/R2 experiment configurations and data preparation tools.
- Joint-allocation, background-supervision and global–local ablation settings.
- Tests for allocation, metrics, timestamp coverage and the training/checkpoint/inference workflow.

Raw measurements, event pools, trained weights, private server scripts, baseline implementations and manuscript files are **not** distributed here. Obtain datasets from their original providers under their terms. This release reorganizes the research implementation into a portable package; full 200-epoch reproduction of every reported table has **not** been rerun with this package. Read [reproduction status](docs/reproducibility.md), especially the historical REDD protocol limitations, before comparing numbers.

## Installation

Use Python 3.9 or newer and an existing Python environment. From this checkout:

```text
python -m pip install -e .
python -m unittest discover -s tests -v
```

Choose a PyTorch build appropriate for your CPU/CUDA hardware before installing if necessary. Local release checks used Python 3.9.21, PyTorch 2.6.0+cpu, NumPy 1.26.4, pandas 2.2.2 and SciPy 1.11.4. GPU training is supported by the CLI but was not exercised in these release checks.

## Model API

```python
import torch
from mparnet import MPARNet, ModelConfig

model = MPARNet(ModelConfig(window=864, appliances=4)).eval()
mains_W = torch.rand(2, 864, 1) * 1500
with torch.no_grad():
    prediction = model(mains_W / 612.0)
power_W = prediction["power"] * 612.0  # B x T x (K + 1); background is last
activity = prediction["state"]       # B x T x K
```

The default joint-allocation model returns nonnegative source powers summing to the scale-aligned measured aggregate at each stage, up to floating-point error. Conservation alone does not establish correct appliance attribution; training supervision supplies additional information. The PA0/PA1 ablations deliberately change the allocation constraint.

## Data and training

Prepare data outside the source checkout. [Data instructions](docs/data.md) specify layouts, timestamps, split dates, target identities and event-pool provenance.

Example after preparing a UK-DALE bundle (replace the absolute paths):

```text
python -m mparnet.datasets.ukdale.prepare --source /absolute/raw/ukdale --output /absolute/prepared/ukdale
python -m mparnet.train --config configs/ukdale.json --data-root /absolute/prepared/ukdale --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda --seeds 1 2 3
```

On Windows, use absolute paths such as `E:/datasets/ukdale`. A seed defaults to `1`; the command above explicitly requests the three manuscript seeds. Training selects the checkpoint using target-averaged **validation** mean absolute error; test data are evaluated after selection. Result and checkpoint directories must be separate and new, so runs are not overwritten.

| Configuration | Targets | Input → supervised output | Sample interval |
|---|---:|---:|---:|
| `configs/redd.json` | 4 | 864 → 864 | 3 s |
| `configs/ukdale.json` | 5 | 464 → 64, center | 6 s |
| `configs/refit_r0.json` | 6 | 864 → 864 | 8 s |
| `configs/refit_r1.json` | 6, role swap | 864 → 864 | 8 s |
| `configs/refit_r2.json` | 6, role swap | 864 → 864 | 8 s |

**REDD:** the converter preserves supplied historical splits; it does not certify household independence or repair legacy event-pool provenance. Known-overlap legacy augmentation is blocked by default. A clean training-only pool is required for a new independent experiment; `--no-augmentation` is available but changes the experiment. See the dedicated [REDD notes](docs/data.md#redd).

## Evaluation and inference

```text
python -m mparnet.evaluate --checkpoint /absolute/checkpoints/RUN/best.pt --data-root /absolute/prepared/ukdale --output /absolute/evaluation/ukdale --device cuda
python -m mparnet.infer --checkpoint /absolute/checkpoints/RUN/best.pt --input /absolute/meter.npz --output /absolute/reconstructed.npz --device cuda
```

Inference input is an NPZ with one-dimensional `mains_W`, optionally `unix`. Readings must be finite, nonnegative and regularly sampled at the configured interval. Split outages into separate calls. No target labels enter the inference API. UK-DALE boundary points lacking real surrounding context are marked uncovered and exported as NaN rather than padded with fabricated context. Model state probabilities are diagnostic outputs, not a final power gate.

Evaluation writes `metrics.json` and `predictions.npz` with watts, state probabilities, signed residual references, timestamps and record IDs. REDD defaults to continuous coverage; `--mode legacy` explicitly requests the archived sampled-window scoring protocol. These score different timestamp sets and must not be interchanged. [Metric definitions](docs/reproducibility.md#metrics) explain the blockwise SAE and dataset-specific F1 conventions.

## Ablations

Pass `--ablation CODE` to the REDD training command. Available paper configurations:

| Code | Change relative to C0 |
|---|---|
| C0 | Full model |
| PA0 | Target-only independent allocation; no background branch/losses |
| PA1 | Independent mains-bounded source shares, including background |
| PA2 | Joint allocation, with background supervision disabled |
| B1 | Background magnitude loss only; no flat/edge terms |
| B2 | Background temporal terms, without background magnitude loss |
| B3 | Additionally smooth changing-background intervals |
| G1 | Local temporal blocks only |
| G2 | Global temporal blocks only |
| G3 | Parameter-matched standard temporal attention blocks |

Internal A1/A2/A3 and PA3 model options retain research-checkpoint compatibility; they are not additional validated public experiments.

## Attribution and licensing

Third-party temporal blocks and their required notices are retained in `mparnet/vendor/`; see [NOTICE](NOTICE) and the vendored [Apache-2.0 license](mparnet/vendor/LICENSE). The root project currently does not declare an additional blanket reuse license. Dataset licenses remain with their providers. The augmentation procedure follows MAT; [reproduction notes](docs/reproducibility.md) distinguish implementation checks from complete result reproduction.
