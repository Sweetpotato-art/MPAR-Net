# Data preparation

Keep raw data, prepared bundles, results and checkpoints outside the source checkout. Dataset download/redistribution rights are not granted by this repository. All date intervals below are half-open: the start is included and the end excluded.

## REDD

The release imports the existing trusted processed archive, rather than guessing the original split construction. Expected files are `train_small.pkl`, `val_small.pkl`, `test_small.pkl`, each a nonempty list of pandas DataFrames. Column order:

```text
main, dish washer, fridge, microwave, washer dryer
```

Each segment must have a contiguous 3-second DatetimeIndex, nonnegative finite watts, at least 864 samples and a feasible aggregate-minus-target residual. Conversion preserves float64 measurements and timestamps, and records source hashes. Pickle loading executes Python objects: only use your own trusted archive.

```text
python -m mparnet.datasets.redd --source /absolute/trusted/redd --output /absolute/prepared/redd --trust-pickle --include-legacy-pools
python -m mparnet.train --config configs/redd.json --data-root /absolute/prepared/redd --output-root /absolute/results --weights-root /absolute/checkpoints --device cuda --allow-legacy-redd-pool
```

The second command explicitly acknowledges the inherited pool provenance for historical table reproduction; it is not a clean independent reassessment. REDD measurements can be obtained from the original REDD dataset; this repository does not redistribute the historical processed archive or reconstruct its household identity from timestamps alone.

### Legacy augmentation provenance

The historical `REDD_pool.pkl`, `poolx.pkl` and `offduration.pkl` do not establish training-only provenance. An audit confirmed events sourced from the validation interval. Historical random-draw logs were not retained, and absence of test-house events has not been fully established. No repaired training result is claimed.

For diagnosis of an archive you already possess, `--include-legacy-pools` converts those three files into arrays while preserving source-house groups. It marks the pool as having known validation-source overlap. Training refuses this pool unless `--allow-legacy-redd-pool` explicitly acknowledges the issue. This opt-in is for historical diagnostics, **not** a remedy for contamination or a recommended clean training protocol.

For new independent augmented experiments, rebuild pools from training-only recordings after excluding validation periods and test households, retaining event and off-duration provenance. The raw-REDD event-pool rebuild is not provided as a completed implementation here. Compatible pool schema:

- `sa_pool.npz`: concatenated 1-D `power`, event `offsets` (N+1), `pool_id` (N), optional `house_id` (N), concatenated `off`, and `off_offsets` (number of groups+1).
- `sa_sources.json`: `groups`, beginning with the exact target order; each entry is a name or an object with `name`. New event metadata should identify household, channel, split and source timestamps. Off durations must have training-only provenance too.
- Add every new file and its SHA-256 to the prepared bundle's `manifest.json`.

Do not label an untraced pool as clean merely to bypass the gate.

## UK-DALE

Provider: [UK-DALE data](https://data.ukedc.rl.ac.uk/browse/edc/efficiency/residential/EnergyConsumption/Domestic/UK-DALE), DOI `10.5286/UKERC.EDC.000004`.

Raw root must contain `house_1/` and `house_2/` with `mains.dat` and appliance `channel_N.dat` files. The preparation script reads active power from the high-frequency mains file and the selected low-frequency submeters. Full details, channel identities, filling rules and assumptions are in `mparnet/datasets/ukdale/protocol.json`.

| Split | House | Dates, Europe/London |
|---|---:|---|
| Train | 1 | 2017-04-23 → 2017-04-24 |
| Validation | 1 | 2017-04-25 → 2017-04-26 |
| Test | 2 | 2013-06-01 → 2013-06-15 |

These are the implemented protocol dates. In particular, the House 2 test dates should not be silently replaced with unavailable 2017 recordings. Targets are dishwasher, fridge, microwave, kettle and washing machine. Resampling is 6 s; input is 464 samples with a supervised 64-sample center. Pools are extracted from the training split only, with source metadata. Missing segments are not bridged by evaluation windows.

```text
python -m mparnet.datasets.ukdale.prepare --source /absolute/raw/ukdale --output /absolute/prepared/ukdale
```

Outputs include split NPZs, a training-only event pool, source metadata, quality report, protocol and integrity manifest. Preparation fails instead of borrowing validation/test events if a training event group is empty.

## REFIT R0/R1/R2

Provider: [REFIT Electrical Load Measurements](https://doi.org/10.15129/31da3ece-f902-4e95-a093-e0a9536983c4). Start from the cleaned `CLEAN_House18.csv`; the raw-root argument names its containing directory. Resampling is 8 s. Dates are UTC:

| Split | Dates |
|---|---|
| Train | 2014-03-08 → 2014-11-01 |
| Validation | 2014-11-01 → 2015-01-01 |
| Test | 2015-01-01 → 2015-05-24 |

```text
python -m mparnet.datasets.refit.prepare --raw-root /absolute/raw/refit --output /absolute/prepared/h18_six_v1
python -m mparnet.datasets.refit.roles.prepare --source /absolute/prepared/h18_six_v1 --output-root /absolute/prepared --roles R1 R2
```

The role command creates `h18_six_r1_v1` and `h18_six_r2_v1` alongside R0. It verifies R0 hashes and reuses its exact training starts, evaluation plan and quality masks without role-specific reselection.

| Physical device | R0 | R1 | R2 |
|---|---|---|---|
| Fridge-freezer, washing machine, desktop, television | Target | Target | Target |
| Dishwasher | Target | Target | Background |
| Microwave | Target | Background | Target |
| Garage fridge | Background | Target | Target |
| Garage freezer, garage washer/dryer | Background | Background | Background |

Use `configs/refit_r0.json`, `refit_r1.json` and `refit_r2.json` with the corresponding bundle. Each has six target outputs plus a background. Device channels and event rules are stored in the bundle's `config.json`. Background also includes other unmetered demand and measurement differences; it is not limited to the three named non-target traces.

Targets supply supervision only. The metered non-target traces retained in prepared REFIT bundles support diagnostics and are never network inputs. Negative measured residuals remain signed at evaluation. Training uses the documented feasibility mask rather than changing the measured aggregate to make a budget feasible.
