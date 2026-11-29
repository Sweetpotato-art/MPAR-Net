# Table reproduction protocol

## Coverage and execution status

Only Tables I--IV and their required dataset settings are exposed. The public tree contains no unit-test suite, diagnostic training mode, unreported model variant, application inference demo, plotting entry point or hyperparameter sweep. Code verification is conducted outside the repository.

Model and loss parity checks, optimizer steps, checkpoint round trips and table-pipeline execution checks are not equivalent to retraining every published number. Full 200-epoch runs were not repeated during code preparation. Raw data, trained weights and a certified corrected REDD comparison are not bundled.

## Training

All reported runs use 200 epochs and batch size 32 with sample augmentation. State/background references are recomputed after augmentation. Target and aggregate watts are divided by 612.

| Method | Optimizer / rate | Scheduler | Training unit |
|---|---|---|---|
| MPAR-Net | Adam / 0.001 | None | Joint sources |
| MAT | Adam / 0.001 | None | Joint targets |
| SGN | Adam / 0.0001 | None | Separate model per appliance |
| Energformer | AdamW, zero weight decay / 0.0001 | Raw-validation-MSE plateau | Separate model per appliance |
| TSILNet | AdamW, zero weight decay / 0.0001 | Raw-validation-MSE plateau | Separate model per appliance |
| STNILM | AdamW, zero weight decay / 0.001 | Raw-validation-MSE plateau | Separate model per appliance |
| NILMFormer | AdamW, zero weight decay / 0.0001 | Raw-validation-MSE plateau | Separate model per appliance |

The plateau scheduler uses patience 5 and eps=1e-7. There is no early stopping. Each appliance selects its lowest validation MAE independently. STNILM retains the 0.1 router-balancing term. SGN uses gated-output MSE plus state BCE. MAT uses power MSE plus state BCE.

MPAR-Net uses three scales, width 64, four heads, local kernel 9 and dropout 0.1. Coarse-to-fine stage weights are (0.25, 0.5, 1), normalized to sum to one. Background amplitude/state/stable/edge coefficients are (1, 0.1, 0.05, 0.1), with a 10 W background-change threshold. State conditioning acts on decoder features.

REDD/UK-DALE visit each stride-one training window once per epoch. REFIT uses 1,000 batches sampled with replacement. MPAR-Net clips gradients at 5 on REDD/UK-DALE; MAT uses 5 on UK-DALE. The archived six-target REFIT runs and REDD MAT do not use a finite clipping bound. The configs retain these execution differences rather than silently homogenizing them.

## Baseline adaptations

- SGN: six valid convolutions plus two dense layers in each of two independent subnetworks. Valid padding is an explicit assumption. Project lengths are 864->864 on REDD and 464->64 on UK-DALE, not its original-paper settings.
- Energformer/TSILNet/STNILM: pinned EDF-Lab/NILMFormer baseline implementations. They receive aggregate power only. Energformer applies sinusoidal positions along the token axis; TSILNet avoids materializing unused attention weights; STNILM uses equivalent unmasked SDPA attention and retains its router loss.
- NILMFormer: pinned EDF model/configuration with diagonal-exclusion SDPA attention. Measured timestamps supply minute/hour/day-of-week/month sine/cosine fields, in that order. Use US/Eastern for REDD and Europe/London for UK-DALE. Calendar fields follow the receiving window after augmentation.
- MAT: original four-target MAT-Conv on REDD and its variable-target adaptation on UK-DALE/REFIT. Regression is multiplied by sigmoid state probability. No background head or measured-budget normalization is added.

Single-appliance models receive full-mixture augmentation before choosing their supervised target. Raw outputs enter training and scheduler calculations; reported baseline powers are clipped nonnegative at evaluation. State heads are not invented for power-only models; their exported state-probability field is NaN and power-derived F1 is used.

## Metrics and Table III

MAE is computed per target in watts; Average is the unweighted target mean within each run. Three-run means and sample standard deviations are then computed. Relative improvement uses unrounded paired means.

SAE follows MAT's blockwise signed-error convention: sum prediction minus reference in each complete 1,200-sample block, take its absolute value, average over blocks and divide by 1,200. Omit the trailing incomplete block. This is not relative energy error. Fewer than 1,200 scored points produce a null SAE.

Table I uses a strict >15 W threshold on predicted/reference power. REFIT uses rounded state-head probabilities; exact 0.5 rounds to zero, preserving the archived NumPy convention.

Table III reuses R0 checkpoints and measured garage fridge/freezer/washer-dryer traces, with thresholds 50/50/20 W. Conditions are all three off or at least one on. For MAT, background is measured aggregate minus the reported target sum; MPAR-Net predicts background explicitly. The signed measured residual is retained. Training feasibility masks never remove test points.

## Historical REDD limitations

Inherited pools include events sourced from the validation period. Actual random-draw logs were not retained; absence of test-house events is not fully established. The converter marks imported pools, and using them requires explicit acknowledgment. No repaired independent comparison is claimed.

MAT historically selected checkpoints on 28,512 of 28,800 validation points; MPAR-Net used all 28,800 with averaged overlapping tail predictions. The MAT REDD config retains sampled selection and its global Torch sampler; other REDD runs use the per-epoch seeded sampler and continuous validation. Formal test scoring retains the archived stride-864 index plan across concatenated segment datasets.

A corrected comparison requires training-only event/off-duration pools and identical checkpoint selection for both models, followed by matched retraining of affected baselines and ablations. Changing prose or replaying only a retained checkpoint does not repair that issue.

## Checkpoint import

Only load trusted checkpoint files. Match method, dataset, target identities, lengths and ablation. For independent baselines specify the target:

```text
python scripts/import_checkpoint.py --input /absolute/research/best.pt --output /absolute/release/best.pt --config configs/sgn_ukdale.json --target fridge --trust-checkpoint
```

Omit --target for joint models. The converter checks tensor keys/shapes and prefixes the MAT wrapper only when all keys match. It does not infer missing experimental identities from weights or claim a new training run.

