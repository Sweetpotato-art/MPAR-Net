# Reproduction status and implementation details

## What was checked for this release

The public package preserves the original MPAR-Net tensor names and architecture. A local comparison with the research implementation checked all three target counts at their configured input lengths:

| Targets / input | Parameters | Maximum forward-output difference | Total-loss difference |
|---|---:|---:|---:|
| 4 / 864 | 1,897,691 | 0 | 0 |
| 5 / 464, output center 64 | 2,215,329 | 0 | 2.98e-8 |
| 6 / 864 | 2,588,519 | 0 | 0 |

These are implementation-parity checks on synthetic input, **not empirical accuracy results**. Legacy event-replacement augmentation was also compared over 20 random seeds; outputs matched after the research pipeline's float32 cast. The public tests exercise conservation at every scale, feasibility masking, empty strata, block metrics, chronological coverage, a one-batch CPU training step, checkpoint reload and aggregate-only inference.

Complete dataset preparation against every raw archive and full 200-epoch runs were not rerun during release preparation. A numerical loss/forward check does not prove exact optimization-trajectory parity across hardware, dependency versions, worker scheduling or kernels. No pretrained checkpoint or certified corrected REDD result is bundled. This repository contains the proposed method, not all baseline code or every manuscript plotting/diagnostic script.

Additional preparation smoke checks used synthetic raw-format UK-DALE files and a synthetic REFIT CSV. UK preparation, REFIT R0 preparation, both role swaps, bundle integrity checks and augmentation loading completed successfully. These checks validate file formats and pipeline wiring, not the statistics or accuracy of the real datasets. A Python wheel was built and its packaged protocol JSONs and third-party license files were checked.

## Training configuration

- Three reconstruction stages: lengths T/4, T/2 and T; source scores are normalized jointly for C0.
- Width 64, four attention heads, local kernel 9, dropout 0.1.
- Adam, learning rate 0.001, batch size 32, 200 epochs, no early stopping.
- Stage weights coarse-to-fine `(0.25, 0.5, 1)`, normalized to sum to one.
- Background magnitude, state, stable-interval and changing-interval weights: `(1, 0.1, 0.05, 0.1)`.
- Background flat-difference threshold: 10 W; target state threshold: strictly above 15 W.
- Input/output watts are normalized by 612. State conditioning enters decoder features; it does not multiply the final power estimate.
- REDD and UK-DALE visit all stride-one training windows once per epoch. REFIT samples 1,000 batches per epoch with replacement.
- REDD/UK-DALE gradient norm is clipped to 5. REFIT's archived six-target implementation uses a nonfinite-gradient check without a finite clipping bound; this is preserved as `null` in its configuration instead of silently claiming all runners use 5.
- Seeds are specified explicitly. A single ordered CPU augmentation stream is used; the portable runner uses zero data-loader workers. Training remains FP32; TF32 may be enabled on supported GPUs and is recorded in the config.

Run output records the complete configuration, seed, data-manifest digest, versions, architecture, per-epoch validation scores and the selected checkpoint digest. Weights are separate from results. Reduced epochs or `--max-batches` mark outputs as smoke tests; they must not be presented as formal benchmark runs.

## Historical REDD limitations

The supplied legacy event pool includes events sourced from the validation period. Actual random draws in historical runs cannot be reconstructed from absent logs. Test-house exclusion has not been fully established. See [data notes](data.md#legacy-augmentation-provenance).

Historical MAT and MPAR-Net also used different REDD validation coverage. For a 28,800-point record and 864-point windows, the sampled protocol scores 28,512 points while continuous coverage scores all 28,800, averaging the overlapping tail. The portable runner consistently selects its own checkpoint using continuous validation; this does **not** retroactively reselect every historical training epoch or repair the earlier comparison. New controlled comparisons require training-only pools and the same selection rule for both models.

REDD test evaluation exposes both modes. `continuous` covers each eligible timestamp and averages overlapping predictions. `legacy` follows the archived stride-864 index sampling across the concatenated stride-one segment datasets and concatenates emitted windows. In the historical six-segment test archive, these protocols need not score the same set or number of timestamps. Always name the coverage mode beside reported metrics.

## Metrics

Mean absolute error (MAE) is computed per target in watts; reported target-averaged MAE is the unweighted average over selected target devices. Signed background references are aggregate minus the sum of targets; evaluation does not clip negative references or discard them using training feasibility masks.

The manuscript SAE follows MAT's blockwise signed-error convention: for each complete block of 1,200 scored samples, sum prediction minus reference, take the absolute value, and divide the block-averaged result by 1,200. The trailing incomplete block is omitted. Samples are concatenated in the chosen evaluation order; errors within a block can cancel. This is not relative energy error. If fewer than 1,200 samples are scored, SAE is `null`, not an invented zero.

Both power-threshold F1 and state-head F1 are exported. REDD/UK-DALE select power F1 with a strict `> 15 W` threshold; REFIT selects state-head F1, preserving the archived NumPy rounding convention (a probability exactly 0.5 rounds to zero). An empty positive denominator returns zero. Do not compare the two F1 variants as if they were identical.

## Importing a research checkpoint

Only load checkpoints you trust: PyTorch pickle files can execute code. Keep the experiment's dataset, target order, window, output length and ablation aligned with the checkpoint. The import command checks tensor keys/shapes and the stored model config when available; it cannot infer a missing device identity from weights alone.

```text
python scripts/import_checkpoint.py --input /absolute/research/best.pt --output /absolute/release/best.pt --config configs/redd.json --trust-checkpoint
```

This creates the release checkpoint wrapper without renaming model tensor keys. No test score is used to select a checkpoint, and imported checkpoints are not advertised as newly retrained models.

## Attribution

The event replacement, amplitude scaling, temporal stretching and insertion procedure follows the multi-appliance-task (MAT) method: [paper](https://arxiv.org/abs/2307.14778). The current operators are packaged separately from baseline model code. Third-party temporal building blocks retain their source revision and Apache-2.0 notice in `mparnet/vendor/UPSTREAM.json` and `LICENSE`. The specific allocation, supervised residual objectives and integrated reconstruction network are implemented in `mparnet/model.py` and `losses.py`.
