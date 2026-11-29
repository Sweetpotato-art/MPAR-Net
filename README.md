# MPAR-Net: manuscript table reproduction

Implementation of **measured-power-guided allocation and reconstruction network (MPAR-Net)** and the six baselines evaluated in the manuscript. This repository contains only code/configuration needed for the reported tables: data preparation, model training, checkpoint evaluation and three-seed table aggregation.

## Table-to-code mapping

| Manuscript table | Included experiments |
|---|---|
| I | REDD and UK-DALE: SGN, Energformer, TSILNet, STNILM, NILMFormer, MAT and MPAR-Net |
| II | REFIT R0/R1/R2: MAT and MPAR-Net |
| III | REFIT R0 conditional target/background MAE; reuse the Table II models |
| IV | REDD C0, PA0/PA1/PA2, B1/B2/B3 and G1/G2/G3 |
| Supplementary S1 | Dataset splits, target identities, sampling and implementation settings |

The exact 29 training recipes and seeds 1/2/3 are listed in [configs/paper_tables.json](configs/paper_tables.json). The full model C0 is reused across ablation groups. No unrelated model variants, unit-test scripts, abbreviated-training entry points, application demo, plotting code or tuning sweep is included.

## Install

Use an existing Python 3.9--3.12 environment:

```text
python -m pip install -e .
```

The dependency file pins the versions used for the public CPU execution checks. Install a matching CUDA build of PyTorch when using a GPU. The historical training environment was PyTorch 2.1.2 / CUDA 11.8; public execution checks use PyTorch 2.6.0. These are not a claim of identical optimization trajectories across environments.

## Prepare data

Use absolute data/result/checkpoint paths outside this checkout. Raw datasets, event pools and weights are not redistributed. [Data instructions](docs/data.md) give the required source layouts and all split dates.

```text
python -m mparnet.datasets.ukdale.prepare --source /absolute/raw/ukdale --output /absolute/prepared/ukdale
python -m mparnet.datasets.refit.prepare --raw-root /absolute/raw/refit --output /absolute/prepared/h18_six_v1
python -m mparnet.datasets.refit.roles.prepare --source /absolute/prepared/h18_six_v1 --output-root /absolute/prepared --roles R1 R2
```

On Windows, replace paths with absolute paths such as E:/datasets/ukdale.

**REDD reproduction has a known data-provenance limitation.** Its trusted historical archive can be converted using:

```text
python -m mparnet.datasets.redd --source /absolute/trusted/redd --output /absolute/prepared/redd --trust-pickle --include-legacy-pools
```

The inherited event pools include validation-period sources; test-house exclusion is not fully established. Conversion marks this limitation. Historical reproduction requires explicit --allow-legacy-redd-pool acknowledgment; that option does not repair the data. New independent experiments require training-only pools and matched model-selection rules. See [reproduction status](docs/reproducibility.md).

## Train reported configurations

Each command defaults to all three manuscript seeds and the fixed 200-epoch / batch-32 configuration. Each independent single-appliance baseline trains and selects a separate model for every target. MAT and MPAR-Net train joint models.

Example Table I, UK-DALE:

```text
python -m mparnet.train --config configs/ukdale.json --data-root /absolute/prepared/ukdale --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda
python -m mparnet.train --config configs/mat_ukdale.json --data-root /absolute/prepared/ukdale --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda
python -m mparnet.train --config configs/sgn_ukdale.json --data-root /absolute/prepared/ukdale --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda
```

The other Table I baseline configs use the same pattern: energformer_ukdale.json, tsilnet_ukdale.json, stnilm_ukdale.json and nilmformer_ukdale.json. Corresponding REDD configs end in _redd.json; MPAR-Net uses redd.json. For a converted historical REDD pool, include --allow-legacy-redd-pool.

Table II uses refit_r0.json / refit_r1.json / refit_r2.json and their mat_ equivalents. Select the corresponding prepared R0/R1/R2 bundle.

Example Table IV:

```text
python -m mparnet.train --config configs/redd.json --ablation B1 --data-root /absolute/prepared/redd --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda --allow-legacy-redd-pool
```

| Code | Reported ablation |
|---|---|
| C0 | Full MPAR-Net |
| PA0 | Independent target shares; no background branch/supervision |
| PA1 | Independent source shares including supervised background |
| PA2 | Joint allocation without background supervision |
| B1 | Background amplitude supervision only |
| B2 | Background temporal supervision without amplitude loss |
| B3 | Additionally smooth changing-background intervals |
| G1 | Local blocks only |
| G2 | Global blocks only |
| G3 | Parameter-matched standard temporal blocks |

Checkpoint selection uses validation MAE only. The REDD MAT config preserves historical sampled validation, while other REDD models use continuous validation. Formal REDD test scoring uses the archived sampled plan. UK-DALE and REFIT use their chronological plans. Result and checkpoint directories must be separate and new.

## Evaluate and aggregate tables

Training writes per-run test.json, predictions.npz and completion metadata. Independent models additionally write these files per appliance. R0 MAT/MPAR-Net runs write conditional.json for Table III.

```text
python -m mparnet.evaluate --checkpoint /absolute/checkpoints/RUN/best.pt --data-root /absolute/prepared/ukdale --output /absolute/evaluation --device cuda
python -m mparnet.tables --results-root /absolute/results --table I II III IV --output /absolute/tables.json
```

For a single-appliance checkpoint, use RUN/APPLIANCE/best.pt. The checkpoint records its target index. Table aggregation requires all three completed seeds, calculates the sample standard deviation (ddof=1), checks target identities/data hashes, and rejects missing runs rather than filling values. Table III verifies the same conditional timestamps for both methods.

MAE/SAE are in watts. SAE follows the manuscript's 1,200-sample block convention. Table I uses strict power >15 W for F1; Table II uses rounded state-head probabilities. [Reproduction details](docs/reproducibility.md) document baseline adaptations and historical limitations. Full 200-epoch numerical reproduction has not been rerun during repository preparation.

## Source attribution

Third-party source notices and licenses remain in the vendor directories; see [NOTICE](NOTICE) and [baseline sources](mparnet/baselines/SOURCES.json). Energformer, TSILNet and STNILM use the pinned EDF baseline reimplementations, with the documented project adapters. SGN is a paper-based reimplementation. This does not claim exact reproduction of those papers' original dataset settings. No additional blanket reuse license is granted by this repository.

