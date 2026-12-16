# H5: Global Fixed Alpha 1.2

Date: 2026-10-24 (Asia/Tokyo).

Implementation, unit tests, and exactly 3 training batches + 1 real validation
batch are complete. **Formal 100-epoch training has NOT been started.** No
checkpoint was saved by the smoke test. The formal log directory does not exist.

## New Files

- `train_pointnet_only_fixedalpha12.py`
- `lib/models/SJNet3_PointNetOnly_FixedAlpha12.py`
- `lib/trainer/trainer_PointNetOnly_FixedAlpha12.py`
- `lib/trainer/smoke_PointNetOnly_FixedAlpha12.py`
- `config/arch/sjnet_pointnet17_fixedalpha12.yaml`
- `tests/test_pointnet_only_fixedalpha12.py`
- `verify_h5_training_recipe.py`
- `H5_FIXEDALPHA12_REPORT.md`

Generated smoke artifacts are confined to:
`logs/SJNet3_PointNetOnly_FixedAlpha12_17ch_smoke_20261024/`.
They include the original config copies, execution log, TensorBoard file,
`smoke_report.json`, `fixedalpha12_smoke_report.json`,
`validation_metrics.jsonl`, `lr_schedule.json`, `preservation_audit.json`,
`H2_H5_comparison.patch`, and `unit_tests.txt`.

## Existing Files

Changed existing source/config/log/checkpoint files: **none**.
H1/H2/H3/H4 files, Dataset, Parser, and existing experiment logs/checkpoints were
not edited, renamed, deleted, or overwritten. SHA-256 checks of 112 pre-existing
source/config/test/log/checkpoint files found 0 changes and 0 missing files.
The filenames and hashes are in `preservation_audit.json`.

The H2 architecture config is byte-identical to
`logs/SJNet3_PointNetOnly_Local3x3_17ch/arch_cfg.yaml`; the current label config is
also byte-identical to that run's saved `data_cfg.yaml`. H5's complete parsed
config equals H2's after normalizing only `model.name`.

Dataset and Parser reuse:
`lib/dataset/SemanticKitti_PointNetOnly.py` and
`lib/dataset/Parser_PointNetOnly.py`. The existing `pointnet_16ch` cache is read
only. There is no encoder training, feature generation, or handcrafted input.

## Model Difference

H2: `(x + context) * mask`

H5: `(x + self.fixed_alpha * context) * mask`

```python
self.register_buffer('fixed_alpha', torch.tensor(1.2, dtype=torch.float32))

def forward(self, x, mask):
    x = x * mask
    context = self.act(self.norm(self.conv(x)))
    return (x + self.fixed_alpha * context) * mask
```

Only the Local Context residual multiplier changes, apart from module/class names
and the module description. The entire encoder/decoder/stem/attention/head code
is H2's code. H2's pre-existing backbone gating is retained unchanged; no new
gate is introduced. There is no alpha parameter, optimizer group, sigmoid,
clamp, alpha map/table, class selection, or two-stage prediction. Each of the
four smoke forwards called Local Context, the feature stem, and the final head
exactly once.

The scalar FP32 buffer has value `1.2000000476837158`, the FP32 representation of
1.2. It is not in `named_parameters()` or the optimizer, `requires_grad=False`,
and `.grad is None`. It moves to CUDA with the model and survives state-dict
save/load. All three optimizer steps and EMA updates preserve its value exactly.
The EMA updater copies this new constant buffer instead of averaging it; EMA
updates for every pre-existing H2 weight/buffer are unchanged.

| Check | H2 | H5 |
|---|---:|---:|
| Trainable parameters | 28,873,322 | 28,873,322 |
| Local Context parameters | 2,336 | 2,336 |
| Additional trainable parameters | N/A | 0 |
| Local Context residual alpha | 1.0 | 1.2 fixed buffer |
| Forward passes per sample | 1 | 1 |

Seeded initial weights match exactly for every common state-dict key. The only
extra H5 key is `local_context.fixed_alpha`.

## Recipe Comparison

The reference is the actual H2 entry point, trainer, config, Dataset, and Parser,
not a newly inferred laboratory recipe. A source-AST test compares the complete
trainer after removing only renamed identities, scratch safety checks, constant
buffer handling, and additional metric recording. Thus the loss, class-weight
calculation, training loop, evaluation corrections, checkpoint logic, and
scheduler step placement retain H2's implementation.

| Setting | H2 | H5 |
|---|---|---|
| Initialization | Scratch | Scratch; pretrained/resume rejected |
| Batch size / resolution | 2 / 512x512 | Identical |
| Input | Cached PointNet 16ch + mask 1ch | Identical |
| Maximum epochs | 100 | 100 |
| Optimizer | AdamW; one group, all model parameters | Identical |
| AdamW defaults | betas=(0.9,0.999), eps=1e-8, amsgrad=False | Identical |
| Weight decay | 0.005 | 0.005 |
| Config/base/maximum LR | 0.003 | 0.003 |
| Effective epoch-0 LR | 0.0003 | 0.0003 |
| Warmup | LambdaLR, `0.1 + 0.9 * epoch/3`, 3 epochs | Identical |
| Constant phase | StepLR gamma=1, stay_epochs=0 | Identical |
| Cosine phase | CosineAnnealingLR T_max=97 | Identical |
| Minimum LR | 0.00002 | 0.00002 |
| Combined scheduler | SequentialLR, milestones=[3,3] | Identical |
| Step unit / position | Once/epoch, after train_epoch and before validation | Identical |
| Main loss | Weighted Focal, gamma=1.0, ignore=0 | Identical |
| Lovasz | 0.50, ignore=0 | Identical |
| Boundary | Mask-averaged BCEWithLogitsLoss, 0.20 | Identical |
| Auxiliary heads 2/4/8 | 0.30 / 0.15 / 0.10 | Identical |
| Aux2/Aux4 decay | Linear epoch 50..60 to zero; zero after 60 | Identical |
| Paste loss weight | 0.00 | 0.00 |
| Class weights | Remapped content; reciprocal(prob+0.01), cap 20, ignored 0 | Identical |
| Gradient clipping | Global max norm 5.0 | Identical |
| EMA | Enabled by default, decay=0.99, every optimizer step | Identical for existing tensors |
| Validation weights | EMA model | EMA model |
| AMP | Training CUDA BF16 autocast + GradScaler; validation FP32 | Identical |
| Seeds | torch=0, NumPy=0 | Identical |
| cuDNN | deterministic=True; GPU benchmark=True, fastest=True | Identical |
| Augmentation | Azimuth roll, 50% flip, 50% chance of 10% feature-cell dropout | Identical |
| Dropout targets | Labels unchanged by feature-cell dropout | Identical |
| RNG sequence | Includes the existing discarded torch.rand draw | Identical |
| Copy-Paste / PolarMix | OFF / OFF | OFF / OFF |
| DataLoader | Workers=4, pinned, persistent, prefetch_factor=4 | Identical |
| Train DataLoader | Shuffle=True, drop_last=True | Identical |
| Valid DataLoader | Shuffle=False, drop_last=False | Identical |
| Train split | 00..07,09,10; 19,130 frames / 9,565 batches | Identical |
| Valid split | 08; 4,071 frames | Identical |
| Configured test split | 08 (unused in this smoke) | Identical |
| Height correction | `max_z=eval_height*5+1`; low 7->2, 8->3 at <-0.8 | Identical |
| Overall IoU/accuracy/class IoU | Existing iouEval, ignore class 0 | Identical |
| Best checkpoint | Strict improvement of overall validation mIoU, initially 0 | Identical |
| Saved best state | epoch, optim, scheduler, model; EMA in model/model_ema | Identical plus alpha buffer |
| Early stopping / min_delta | None | None |
| Small-class mIoU | Not separately recorded | Added observation only |

Class-weight vector observed at H5 startup (identical H2 calculation):

```text
[0.0, 19.008569717407227, 20.0, 20.0, 20.0, 20.0, 20.0,
 20.0, 20.0, 4.789350509643555, 20.0, 6.496752738952637,
 20.0, 7.008383274078369, 12.141926765441895, 3.6125195026397705,
 20.0, 11.345297813415527, 20.0, 20.0]
```

## Learning Rates

`verify_h5_training_recipe.py` extracts and executes the actual optimizer-through-
scheduler AST block from each trainer against a dummy CPU parameter. It records
the LR before the epoch-end scheduler step, exactly as the training batches use
it. There are **zero training batches and zero optimizer steps** in this check.
All 100 epoch LRs match exactly, as do optimizer defaults and terminal LR.
Duplicate milestone `[3,3]` and the zero-length hold phase are preserved, not
rewritten. Expected scheduler-only warnings are captured in the JSON artifact.

| Epoch | H2 used LR | H5 used LR | Equal |
|---:|---:|---:|:---:|
| 0 | 3.000000000000e-4 | 3.000000000000e-4 | Yes |
| 1 | 1.200000000000e-3 | 1.200000000000e-3 | Yes |
| 2 | 2.100000000000e-3 | 2.100000000000e-3 | Yes |
| 3 | 3.000000000000e-3 | 3.000000000000e-3 | Yes |
| 5 | 2.996875211094e-3 | 2.996875211094e-3 | Yes |
| 10 | 2.961871681724e-3 | 2.961871681724e-3 | Yes |
| 24 | 2.668453470513e-3 | 2.668453470513e-3 | Yes |
| 50 | 1.582357710951e-3 | 1.582357710951e-3 | Yes |
| 75 | 4.823115718556e-4 | 4.823115718556e-4 | Yes |
| 99 | 2.078140212218e-5 | 2.078140212218e-5 | Yes |

The configured minimum 2e-5 is reached by the scheduler step **after** epoch 99;
it is not the LR used during epoch 99. Full-precision values and all 100 LRs are
saved in `lr_schedule.json`. Recheck without training:

```bash
.venv/bin/python -B verify_h5_training_recipe.py
```

## Unit Tests

H5-specific: **14/14 passed**. The full H1/H2/H3/H4/H5 suite collected 74 tests:
**72 passed, 2 skipped**, no failures/errors. The skipped tests are the existing
H2/H3 opt-in GPU tests; the real full-resolution H5 GPU smoke ran separately.
All six new Python files also pass syntax compilation without bytecode writes.
The regression output and exact command are saved in `unit_tests.txt`.

- Alpha=1.0 unit-only override: exact zero maximum error for logits, aux2, aux4,
  aux8, and boundary with identical synthetic initial weights; CPU input
  `[2,17,32,320]`. Alpha is restored to 1.2 immediately after this test.
- Alpha=1.2 Local Context formula: exact maximum error 0.0; maximum difference
  from alpha=1.0 is 0.9798154830932617 on a nonzero synthetic context.
- Outside-mask maximum: exactly 0.0, including the all-empty input case.
- RingConv constructor, norm, ReLU, circular azimuth and zero radial padding
  match H2. No empty-cell input contamination.
- Optimizer updates RingConv, not alpha; alpha has no gradient or optimizer entry.
- Buffer serialization and CPU placement pass; CUDA placement passes in smoke.
- All shared seeded weights and parameter counts match exactly.
- Whole model source matches H2 after only the specified alpha/name changes.
- Whole trainer recipe parity, complete config equality, saved H2 config match,
  100-epoch actual LR equality, EMA behavior, small mIoU recording, scratch
  guards, CLI help, and existing-log non-deletion all pass.

## GPU Smoke

Environment: Python 3.10.19, PyTorch 2.10.0+cu128, CUDA build 12.8,
NVIDIA GeForce RTX 5070 (12,227 MiB reported total).

Executed only:

```bash
.venv/bin/python -B train_pointnet_only_fixedalpha12.py \
  --dataset SemanticKitti \
  --arch_cfg config/arch/sjnet_pointnet17_fixedalpha12.yaml \
  --data_cfg config/labels/semantic-kitti.yaml \
  --log logs/SJNet3_PointNetOnly_FixedAlpha12_17ch_smoke_20261024 \
  --smoke_batches 3
```

The original real training/validation loops and loaders were bounded to 3 training
batches (6 samples, 3 optimizer steps) and 1 validation batch (2 frames from real
sequence 08). No train-frame substitution, resolution/batch change, epoch loop,
scheduler step, checkpoint save, or formal training was performed. Online and
EMA alpha remain exactly equal to the initial FP32 value. No OOM, NaN, or Inf.
After process exit, GPU memory returned to about 662 MiB and utilization to 0%.

| Tensor | Observed shape |
|---|---|
| Dataset PointNet feature batch | `[2,16,512,512]` |
| Observation mask | `[2,1,512,512]` |
| Model concatenated input | `[2,17,512,512]` |
| Local Context input/output | `[2,16,512,512]` |
| Final logits / aux2 / aux4 / aux8 | Each `[2,20,512,512]` |
| Boundary | `[2,1,512,512]` |

| Batch | Training loss | RingConv grad norm | JunNet stem grad norm | JunNet final grad norm |
|---:|---:|---:|---:|---:|
| 1 | 5.2244377136 | 1.0282176733 | 0.6439874768 | 0.5330208540 |
| 2 | 5.0165362358 | 0.9727817774 | 0.6636477709 | 0.4867141843 |
| 3 | 4.9273595810 | 0.9033352137 | 0.6335110068 | 0.5364969373 |

All gradients are finite/nonzero after unscale and clipping; all three observed
weights changed on every optimizer step. The shared smoke also checked every
present parameter gradient and every updated parameter for finiteness.

Copy-Paste probability: **0.0** in both datasets. Paste-mask sum: **0.0** in
every training/validation smoke batch and both unaugmented sample checks.
PointNet/cache vs observation-mask occupancy mismatch: **0 cells** for both
checked sequence-00 and sequence-08 samples. Empty-cell Local Context output:
exactly 0.0 in all four forwards.

| Memory | Peak allocated | Peak reserved |
|---|---:|---:|
| Training | 8.033 GiB | 8.881 GiB |
| Overall, including FP32 validation | **8.789 GiB** | **9.844 GiB** |

The bounded validation loss was 5.0611634254, accuracy 0.0705257226,
overall mIoU 0.0124819995, and small-class mIoU 0.0017594618, recorded along with
all 20 class IoUs. **These are smoke diagnostics after three updates on only two
validation frames, not full-validation performance or evidence of improvement.**

## Validation Recording

Formal validation remains sequence 08, all 4,071 frames, with EMA weights and the
unchanged height-based rider correction. Small-class mIoU is the simple mean of
class IoUs `[2,3,6,7,8,18,19]` (bicycle, motorcycle, person, bicyclist,
motorcyclist, pole, traffic-sign), with no special weighting or exclusions.
It is appended to `validation_metrics.jsonl` alongside loss, accuracy, overall
mIoU, and class-wise IoU, and to TensorBoard `validating/small_mIoU`.
It does not participate in loss, optimizer, predictions, or best-model selection.

## Formal Command - NOT RUN

Run from `/home/shiny/CRS-JUNet` only after approval:

```bash
uv run python train_pointnet_only_fixedalpha12.py \
  --dataset SemanticKitti \
  --arch_cfg config/arch/sjnet_pointnet17_fixedalpha12.yaml \
  --data_cfg config/labels/semantic-kitti.yaml \
  --log logs/SJNet3_PointNetOnly_FixedAlpha12_17ch
```

This starts from scratch with alpha=1.2, batch 2, CP off, and 100 maximum epochs.
Do not pass `--resume` or `--pretrained`; both are explicitly rejected. An existing
log path is rejected without deleting any contents. The formal log directory
was confirmed absent after the smoke test.

## Git State

`git diff --stat`: empty. `git diff --name-only`: empty. No tracked files changed.
The existing H1/H2/H3/H4 source files were already untracked when work began;
the new H5 files are also untracked. Therefore an ordinary Git diff does not
represent these new files. Nothing was staged, committed, or reverted.

For transparent H2/H5 source comparison, the actual four-file
`git diff --no-index` output is saved in the smoke log as
`H2_H5_comparison.patch`. Its statistics are:

```text
entry point:  14 insertions, 8 deletions
model:         7 insertions, 6 deletions
trainer:      30 insertions, 6 deletions
config:        1 insertion,  1 deletion
```

These are pairwise H2-vs-H5 differences, not edits to H2. Final `git status
--short` is recorded in the smoke log's `git_status.txt`.

Implementation and smoke verification are finished. Formal training remains
stopped pending the user's confirmation.
