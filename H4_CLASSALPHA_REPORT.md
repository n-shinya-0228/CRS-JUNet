# H4: PointNet-only + Class-wise Fixed Alpha Local Context

Verified on 2026-10-17 (Asia/Tokyo). Implementation, unit tests, and the requested
bounded GPU smoke tests are complete. **Formal training was NOT started.**
The formal Soft log directory has not been created, so the existing-log
protection will allow the future command below to create it.

## 1. New Files and Existing-File Protection

- `train_pointnet_only_classalpha.py`
- `lib/models/SJNet3_PointNetOnly_ClassAlpha.py`
- `lib/trainer/trainer_PointNetOnly_ClassAlpha.py`
- `config/arch/sjnet_pointnet17_classalpha.yaml`
- `tests/test_pointnet_only_classalpha.py`
- `lib/trainer/smoke_PointNetOnly_ClassAlpha.py`
- `lib/utils/classalpha_stats.py`
- `H4_CLASSALPHA_REPORT.md`

Only these H4 files were added. All 17 snapshotted H1/H2/H3/shared source files
have identical SHA-256 hashes before/after the work. Existing configs, models,
Dataset/Parser, logs, and checkpoints were not overwritten. The shared Dataset
only reads the existing PointNet/Polar caches; no cache or PointNet encoder was
generated or trained. Nothing was staged or committed.

## 2. H2/H4 Model Difference

H4 copies H2's backbone and Local Context implementation. The existing
`RingConv2d` is reused with circular azimuth padding and zero radial padding.
The Local Context still has one 3x3 16-to-16 convolution, affine InstanceNorm
without running statistics, and ReLU. The only change within that block is:

```python
x = x * mask
context = self.act(self.norm(self.conv(x)))
return (x + alpha_map * context) * mask
```

H4 runs the same instance of that backbone twice:

1. Stage1: global alpha 1.2, eval mode, no_grad.
2. Build and detach a predicted alpha map.
3. Restore every module's original train/eval flag.
4. Stage2: same weights, original mode, cell-wise alpha.
5. H2's unchanged loss and optimizer apply only to Stage2.

Global mode also runs both stages, with alpha 1.2 in both.
There is one JunNet instance per online/EMA model, not an independent Stage1
network. No head, attention, convolution scale, or trainable context scalar was
added. H2's unrelated existing backbone parameters remain as in H2.

| Item | H2 | H4 |
|---|---:|---:|
| Trainable model parameters | 28,873,322 | 28,873,322 |
| Difference | | 0 |
| Fixed table buffer | none | 20 FP32 values |
| Forward passes per batch | 1 | 2 |

Seed-0 common initial weights are exactly identical. With a supplied all-one
alpha map, H4's single-stage outputs exactly equal H2 for every original output
key. The CPU equivalence test uses the real, unchanged backbone at 32x320 to keep
the unit test bounded; all GPU smoke inputs use the requested 512x512.

## 3. Fixed Class Alpha Table

These are the values specified by the user from lab D.1b. IDs 0 and 8 are
**provisional fallbacks**, not measured per-class optima. The lab's inference-only
D.2 and this new from-scratch training experiment are distinct.

| Learning ID | Class | Alpha | Provenance |
|---|---|---:|---|
| 0 | unlabeled | 1.2 | Provisional global-best fallback |
| 1 | car | 1.0 | User-supplied D.1b class value |
| 2 | bicycle | 1.6 | User-supplied D.1b class value |
| 3 | motorcycle | 1.2 | User-supplied D.1b class value |
| 4 | truck | 1.6 | User-supplied D.1b class value |
| 5 | other-vehicle | 1.6 | User-supplied D.1b class value |
| 6 | person | 0.6 | User-supplied D.1b class value |
| 7 | bicyclist | 0.8 | User-supplied D.1b class value |
| 8 | motorcyclist | 1.2 | Provisional global-best fallback |
| 9 | road | 0.8 | User-supplied D.1b class value |
| 10 | parking | 0.6 | User-supplied D.1b class value |
| 11 | sidewalk | 0.8 | User-supplied D.1b class value |
| 12 | other-ground | 1.6 | User-supplied D.1b class value |
| 13 | building | 1.1 | User-supplied D.1b class value |
| 14 | fence | 1.6 | User-supplied D.1b class value |
| 15 | vegetation | 1.6 | User-supplied D.1b class value |
| 16 | trunk | 1.0 | User-supplied D.1b class value |
| 17 | terrain | 1.6 | User-supplied D.1b class value |
| 18 | pole | 1.3 | User-supplied D.1b class value |
| 19 | traffic-sign | 1.3 | User-supplied D.1b class value |

`class_alpha` is a persistent registered buffer, absent from optimizer parameter
groups and saved in state_dict/checkpoints. CUDA movement and CPU reads of the
buffer were checked in the real smoke. State-dict save/load is unit tested.
EMA copies this fixed buffer exactly rather than averaging it.

## 4. Alpha Formulas, Labels, and Precision

For Stage1 logits L and fixed table a:

- Soft: `alpha_map = sum_c(softmax(L.float(), dim=1)[c] * a[c])`.
- Hard: `alpha_map = a[L.argmax(dim=1)].unsqueeze(1)`.
- Global: `alpha_map = 1.2` at every cell.

All 20 probabilities, including learning ID 0, participate in Soft.
The table and alpha maps are not learned; Stage1 logits and alpha maps have
requires_grad=False and grad_fn=None.

The public forward accepts only input features/mask, with no label argument.
Ground truth enters the unchanged Stage2 loss and metric code. Unit tests change
only labels with the same real model/input/seed in eval mode and confirm exact
equality of Stage1 logits, alpha maps, and Stage2 logits in all three modes.
Only the loss changes.

Stage1 keeps the surrounding autocast precision, but disables its weight-cast
cache. This prevents no-grad Stage1 casts from being reused as detached weights
in Stage2 within the same outer AMP context. A CPU BF16 regression test reproduces
the issue without that protection and passes with it. Stage2 retains H2's normal
BF16 autocast and GradScaler. Validation retains H2's FP32 policy.

Stage1 temporarily disables Dropout. InstanceNorm continues using input
statistics in both modes because track_running_stats=False, exactly as in H2.
A normalization probe verifies that tracked statistics update only in Stage2.
Mixed module flags, and restoration on a Stage1 exception, are tested.

## 5. Real GPU Smoke Results

GPU: NVIDIA GeForce RTX 5070. Batch size 2; full 512x512 resolution; fresh random
initialization; configured train/validation splits. Training samples: 19,130;
validation samples: 4,071. The shared Dataset validated cache coverage for those
splits. Sample occupancy comparisons have zero mismatched cells and no NaN/Inf.

Successful log:

`logs/SJNet3_PointNetOnly_ClassAlpha_Soft_17ch_smoke_20261017_v2`

Executed exactly 3 Soft training batches (3 optimizer steps) and 1 real sequence-08
validation batch through the copied H2 train_epoch/validate loops. Additional
Hard and Global forward-only checks use real validation features, each retaining
both stages. No epoch loop, scheduler advancement, full training, or checkpoint
save was performed.

| Tensor | Actual Shape |
|---|---|
| PointNet features | [2,16,512,512] |
| Observation mask | [2,1,512,512] |
| Model input | [2,17,512,512] |
| Stage1 logits | [2,20,512,512] |
| Alpha map | [2,1,512,512] |
| Refined features | [2,16,512,512] |
| Stage2 logits | [2,20,512,512] |
| Stage2 aux2/aux4/aux8 | [2,20,512,512] |
| Stage2 boundary | [2,1,512,512] |

All outputs/losses/gradients are finite. Stage1 ran without gradients;
Stage2 propagated nonzero gradients to Local Context, the backbone, and the
final head. The convolution changed after every optimizer step. No Stage1 loss
or extra optimizer step was added.

Gradient norms below are after H2's unscale and max_norm=5 clipping:

| Batch | Train Loss | RingConv Grad Norm | Stem Grad Norm | Final Head Grad Norm | RingConv Updated |
|---|---:|---:|---:|---:|---|
| 1 | 5.224120 | 1.054831 | 0.662044 | 0.518846 | yes |
| 2 | 4.995461 | 1.026940 | 0.688671 | 0.528346 | yes |
| 3 | 4.901607 | 0.852576 | 0.621563 | 0.571193 | yes |

EMA validation loss: 5.059350.
Validation accuracy 0.072492 and mIoU
0.012386 are bounded smoke diagnostics after only three updates,
not trained-model performance or evidence of improvement over H2.

Copy-Paste is OFF; every checked paste_mask sum is 0.0.
Outside-mask refined features are exactly zero in every checked stage.
Alpha values lie within [0.6, 1.6], allowing FP32 rounding of the endpoints.
No OOM occurred. Fixed online/EMA tables remain exactly equal after updates.

The initial diagnostic attempt stopped before optimizer.step because the AMP
cast-cache regression above was detected. Its failed log remains intact at
`logs/SJNet3_PointNetOnly_ClassAlpha_Soft_17ch_smoke_20261017`.
After fixing the Stage1 cast cache, the complete requested smoke passed in the
new v2 directory. No batch size, resolution, optimizer, LR, loss, or model
structure was reduced to obtain the pass.

## 6. Observed-Cell Alpha Statistics

Each row below uses the same 81,828 observed cells in the validation batch.
Soft uses EMA after the three smoke updates. Hard/Global use that same EMA
snapshot for their extra forward checks.

| Mode | Observed Cells | Min | Mean | Std (Population) | Max |
|---|---:|---:|---:|---:|---:|
| soft | 81828 | 0.925679 | 1.182301 | 0.031645 | 1.296405 |
| hard | 81828 | 0.600000 | 1.111654 | 0.260665 | 1.600000 |
| global | 81828 | 1.200000 | 1.200000 | 0.000000 | 1.200000 |

Soft histogram: 0.0330% in [0.9,1.0), 1.6767% in [1.0,1.1),
68.9764% in [1.1,1.2), and 29.3139% in [1.2,1.3).
Other bins are empty in this tiny random-initialization smoke sample.

Hard alpha usage:

| Alpha | Observed Cells |
|---|---:|
| 0.6 | 8.6987% |
| 0.8 | 14.3386% |
| 1.0 | 11.8725% |
| 1.1 | 0.4962% |
| 1.2 | 49.5307% |
| 1.3 | 4.9372% |
| 1.6 | 10.1261% |

Stage1 argmax rates for the target classes: bicycle 5.0863%, motorcycle 4.6402%,
person 1.1500%, bicyclist 0.0574%, pole 4.7478%, traffic-sign 0.1894%.
Bicyclist and traffic-sign predictions are rare in this smoke sample.
Alpha values are shared between classes, so an alpha's usage rate alone cannot
identify its originating class. In Soft mode these argmax rates describe the
provisional predictions, not hard alpha assignments. Full histograms and
per-class rates are retained in the JSON report.

Every future validation records epoch, validation accuracy/mIoU, mode,
observed-cell count, alpha mean/std/min/max, 10-bin histogram, and Stage1 class
rates in log.txt, alpha_validation.jsonl, and TensorBoard. Hard mode also records
alpha usage percentages. Batches are streamed without retaining validation maps.

## 7. GPU Memory and H2 Speed Comparison

The H2 reference used the unchanged H2 config/Trainer in a separate process and
a new H4-owned directory `logs/H4_H2_reference_smoke_20261017`.
Both runs use the same existing bounded smoke loop, batch 2, 3 training batches,
and 1 validation batch, with no checkpoints loaded.

| Measurement | H2 | H4 Soft |
|---|---:|---:|
| Peak allocated (GiB) | 8.795634 | 8.794448 |
| Peak reserved (GiB) | 9.837891 | 10.166016 |
| Seconds / iteration | 0.398452 | 0.499016 |
| Scans / second | 5.019426 | 4.007892 |

H4's measured iteration time is 25.24% longer.
These are approximate instrumented timings from the final two training steps,
excluding the first CUDA/cuDNN warmup step. The interval covers model forward,
loss, backward, and optimizer completion; it excludes DataLoader, EMA update,
and metrics. Instrumentation overhead is included. It is not an end-to-end
100-epoch runtime forecast. H4's extra Hard/Global forwards did not raise its
recorded peaks.

## 8. H2/H4 Training Recipe Equality

The reference was read from H2's existing entry, Trainer, and YAML. H2's current
arch config is byte-identical to its saved training arch_cfg.yaml.

| Condition | Actual H2 | H4 |
|---|---|---|
| Batch / maximum epochs | 2 / 100 | Identical |
| Initialization | From scratch | From scratch; pretrained/resume rejected |
| Optimizer | AdamW, one parameter group | Identical |
| Weight decay | 0.005 | Identical |
| YAML/base/max LR | 0.003 | Identical |
| Effective initial LR | 0.0003 | Identical; confirmed in smoke logs |
| Warmup | LambdaLR, factor 0.1 + 0.9 * epoch/3, 3 epochs | Identical source |
| Scheduler | SequentialLR: warmup -> constant StepLR -> cosine | Identical source |
| Constant stage | 0 epochs; milestones [3,3]; gamma 1 | Identical |
| Cosine / minimum LR | T_max 97 / eta_min 0.00002 | Identical |
| scheduler.step | Epoch-based, after train_epoch and before validation | Identical |
| Main loss | Weighted Focal, gamma 1, ignore 0, coefficient 1 | Identical |
| Lovasz | Weight 0.50, ignore 0 | Identical |
| Boundary | Masked BCEWithLogitsLoss, weight 0.20 | Identical |
| Aux2/4/8 | Weights 0.30/0.15/0.10 | Identical |
| Auxiliary decay | Aux2/4 linearly to 0 during loop epochs 50..60 | Identical |
| Paste loss | Weight 0.00 | Identical |
| Class weights | Remap/sum DATA.content, normalize by sum+1e-6, reciprocal with epsilon 0.01, cap 20, ignored class 0 -> 0 | Identical code and label config |
| EMA | Enabled, decay 0.99, update per optimizer step, validation uses EMA | Same; new fixed buffer copied exactly |
| Training AMP | CUDA BF16 + GradScaler('cuda') | Same; Stage1 disables cast cache to preserve Stage2 gradients |
| Validation precision | FP32 without autocast | Identical |
| Gradient clipping | max_norm 5.0 | Identical |
| Augmentation | Uniform azimuth roll; flip p=0.5; 10% feature-cell dropout with p=0.5 | Same shared Dataset |
| Copy-Paste / PolarMix | OFF / OFF | Identical |
| Dropout | 0.3 | Identical |
| Seeds | torch.manual_seed(0), np.random.seed(0) | Identical |
| cuDNN | deterministic=True; benchmark/fastest=True on CUDA | Identical |
| DataLoader | workers 4, pin_memory, persistent_workers, prefetch_factor 4 | Same shared Parser |
| Training sampling | Shuffle and drop_last enabled | Identical |
| Validation sampling | No shuffle, no drop_last | Identical |
| Input / cache | 17ch, 512x512 / pointnet_16ch | Identical |
| Train / validation splits | Configured SemanticKITTI splits | Identical |
| Reporting | Every 3000 batches / validation every epoch | Identical |
| Checkpoint | Strict highest validation mIoU, initial best 0, no min_delta; best_val.path | Identical |
| Checkpoint payload | epoch, optim, scheduler, model; EMA also saved and used as model | Identical; includes new buffer |
| Early stopping | None; at most 100 epochs | Identical |
| Evaluation correction | Existing height-based rider correction | Identical |

No extra Python random seed or DataLoader generator was introduced. The copied
cuDNN settings do not promise bit-for-bit deterministic CUDA runs.
All existing loss, optimizer, schedule, and training-batch code is preserved.
Model execution differs because H4 uses two stages; any future accuracy change
cannot be attributed solely to class-wise alpha without considering that procedure.
Global is available as the two-stage control.

## 9. Reproduction and Future Formal Commands

Executed successful H4 smoke:

```bash
.venv/bin/python -B train_pointnet_only_classalpha.py \
  --dataset SemanticKitti \
  --arch_cfg config/arch/sjnet_pointnet17_classalpha.yaml \
  --data_cfg config/labels/semantic-kitti.yaml \
  --log logs/SJNet3_PointNetOnly_ClassAlpha_Soft_17ch_smoke_20261017_v2 \
  --smoke_batches 3
```

That directory already exists; a later smoke must use a new directory.

**Future Soft formal command (NOT executed):**

```bash
uv run python train_pointnet_only_classalpha.py \
  --dataset SemanticKitti \
  --arch_cfg config/arch/sjnet_pointnet17_classalpha.yaml \
  --data_cfg config/labels/semantic-kitti.yaml \
  --log logs/SJNet3_PointNetOnly_ClassAlpha_Soft_17ch
```

For a separate Hard run, add `--alpha_mode hard` and use
`logs/SJNet3_PointNetOnly_ClassAlpha_Hard_17ch`.
For the separate two-stage Global control, add `--alpha_mode global` and use
`logs/SJNet3_PointNetOnly_ClassAlpha_Global_17ch`.
The effective mode is saved in each experiment's own arch_cfg.yaml.
Existing log directories are rejected; no directory is deleted.
The main config defaults to Soft. No guard against formal training was added,
but no formal command was executed in this task.

## 10. Tests and Git

Unit test command:

```bash
.venv/bin/python -B -m unittest discover -s tests \
  -p 'test_pointnet_only_classalpha.py' -v
```

**19 tests passed**. Coverage includes exact table/checkpoint buffer behavior;
Hard/Soft/Global math; known probability 0.88; one-hot Soft/Hard equality;
masking/polar padding; Stage1 no-grad and Stage2 gradient flow; train/eval
restoration including exceptions; normalization updates; CPU BF16 cast-cache
regression; real-backbone label independence in all modes; common weights and
H2 single-stage equivalence; class-table EMA; observed-cell statistics;
H2 loss/optimizer/scheduler/epoch/checkpoint parity; CLI mode archival and
rejection of resume/pretrained, invalid smoke sizes, and existing logs.
All six new Python files compile successfully.

`git diff --stat`: empty, exit 0.
`git diff --name-only`: empty, exit 0.
Reason: the existing experiments and all new H4 files are untracked; ordinary
git diff does not include them. git status shows the new H4 files as untracked.
No stage/commit operation was performed. The following actual pairwise
`git diff --no-index` output makes the H2-to-H4 differences reviewable.

## Appendix: Actual H2-to-H4 Diff

```diff
diff --git a/lib/models/SJNet3_PointNetOnly_Local3x3.py b/lib/models/SJNet3_PointNetOnly_ClassAlpha.py
index d10721c0..31e3ea78 100644
--- a/lib/models/SJNet3_PointNetOnly_Local3x3.py
+++ b/lib/models/SJNet3_PointNetOnly_ClassAlpha.py
@@ -1,4 +1,4 @@
-"""H2: one masked residual polar context block before the unchanged H1 stem."""
+"""H4: prediction-conditioned fixed class alpha with one shared two-stage backbone."""
 
 import torch
 import torch.nn as nn
@@ -10,20 +10,29 @@ from .SJNet3_PointNetOnly import (
 )
 
 
-class PointNetLocalContext(nn.Module):
+# IDs 0 and 8 use a provisional global-best fallback, not measured class optima.
+CLASS_ALPHA = (
+    1.2, 1.0, 1.6, 1.2, 1.6, 1.6, 0.6, 0.8, 1.2, 0.8,
+    0.6, 0.8, 1.6, 1.1, 1.6, 1.6, 1.0, 1.6, 1.3, 1.3,
+)
+GLOBAL_ALPHA = 1.2
+ALPHA_MODES = ("global", "hard", "soft")
+
+
+class ClasswisePointNetLocalContext(nn.Module):
     def __init__(self, channels=16):
         super().__init__()
         self.conv = RingConv2d(channels, channels, kernel_size=3, stride=1, bias=False)
         self.norm = nn.InstanceNorm2d(channels, affine=True)
         self.act = nn.ReLU(inplace=True)
 
-    def forward(self, x, mask):
+    def forward(self, x, mask, alpha_map):
         x = x * mask
         context = self.act(self.norm(self.conv(x)))
-        return (x + context) * mask
+        return (x + alpha_map * context) * mask
 
 
-class SJNet3_PointNetOnly_Local3x3(nn.Module):
+class SJNet3_PointNetOnly_ClassAlpha(nn.Module):
     """
     Lighter defaults:
       - aspp_out: 384 -> 256
@@ -41,15 +50,22 @@ class SJNet3_PointNetOnly_Local3x3(nn.Module):
         swa_heads: int = 4,
         swa_window: Tuple[int, int] = (8, 8),
         return_aux: bool = True,
+        alpha_mode: str = 'soft',
     ):
         super().__init__()
+        if nclasses != len(CLASS_ALPHA):
+            raise ValueError("H4 requires the 20 SemanticKITTI learning IDs")
+        if alpha_mode not in ALPHA_MODES:
+            raise ValueError(f"Unknown alpha_mode: {alpha_mode}")
+        self.alpha_mode = alpha_mode
+        self.register_buffer("class_alpha", torch.tensor(CLASS_ALPHA, dtype=torch.float32))
         self.return_aux = return_aux
         self.in_channels = int(in_channels)
         self.feature_channels = self.in_channels - 1
 
         if self.in_channels != 17:
             raise ValueError(
-                f"SJNet3_PointNetOnly_Local3x3 expects 17 channels "
+                f"SJNet3_PointNetOnly_ClassAlpha expects 17 channels "
                 f"(16 PointNet + 1 mask), got {self.in_channels}"
             )
 
@@ -118,9 +134,46 @@ class SJNet3_PointNetOnly_Local3x3(nn.Module):
         self.final_logits = nn.Conv2d(base_ch, nclasses, 1)
 
         # Build after the backbone to preserve its seeded H1 initialization.
-        self.local_context = PointNetLocalContext(self.feature_channels)
+        self.local_context = ClasswisePointNetLocalContext(self.feature_channels)
+
+    @torch.no_grad()
+    def alpha_from_logits(self, stage1_logits):
+        if stage1_logits.ndim != 4 or stage1_logits.shape[1] != len(CLASS_ALPHA):
+            raise ValueError("Expected Stage1 logits [B, 20, H, W]")
+        if self.alpha_mode == "global":
+            return torch.full_like(stage1_logits[:, :1], GLOBAL_ALPHA, dtype=torch.float32)
+        if self.alpha_mode == "hard":
+            return self.class_alpha[stage1_logits.argmax(dim=1)].unsqueeze(1).detach()
+        if self.alpha_mode == "soft":
+            probs = torch.softmax(stage1_logits.float(), dim=1)
+            return (probs * self.class_alpha.view(1, 20, 1, 1)).sum(dim=1, keepdim=True).detach()
+        raise ValueError(f"Unknown alpha_mode: {self.alpha_mode}")
 
     def forward(self, x):
+        if x.ndim != 4 or x.shape[1] != self.in_channels:
+            raise ValueError(f"Expected input [B, {self.in_channels}, H, W], got {tuple(x.shape)}")
+        global_map = torch.full_like(x[:, :1], GLOBAL_ALPHA, dtype=torch.float32)
+        modes = [(module, module.training) for module in self.modules()]
+        try:
+            self.eval()
+            # A no-grad autocast weight cache would also detach Stage2's shared weights.
+            with torch.no_grad(), torch.autocast(
+                x.device.type, enabled=torch.is_autocast_enabled(x.device.type),
+                dtype=torch.get_autocast_dtype(x.device.type), cache_enabled=False,
+            ):
+                stage1_logits = self._forward_stage(x, global_map)["logits"]
+                alpha_map = self.alpha_from_logits(stage1_logits).detach()
+        finally:
+            # Restore mixed train/eval states exactly, including deliberately frozen layers.
+            for module, training in modes:
+                module.training = training
+
+        outputs = self._forward_stage(x, alpha_map)
+        outputs["stage1_logits"] = stage1_logits
+        outputs["alpha_map"] = alpha_map
+        return outputs
+
+    def _forward_stage(self, x, alpha_map):
         if x.ndim != 4 or x.shape[1] != self.in_channels:
             raise ValueError(
                 f"Expected input [B, {self.in_channels}, H, W], got {tuple(x.shape)}"
@@ -128,7 +181,7 @@ class SJNet3_PointNetOnly_Local3x3(nn.Module):
 
         feat_in = x[:, :self.feature_channels, :, :]
         m = x[:, self.feature_channels:self.in_channels, :, :]
-        feat_in = self.local_context(feat_in, m)
+        feat_in = self.local_context(feat_in, m, alpha_map)
 
         # mask-aware gate
         s0 = self.stem_feat(feat_in)              # (B, C, H, W)

diff --git a/lib/trainer/trainer_PointNetOnly_Local3x3.py b/lib/trainer/trainer_PointNetOnly_ClassAlpha.py
index 471ea9e1..3c61571f 100644
--- a/lib/trainer/trainer_PointNetOnly_Local3x3.py
+++ b/lib/trainer/trainer_PointNetOnly_ClassAlpha.py
@@ -4,7 +4,7 @@
 # - combines CE/Focal + Lovasz (optional) + Boundary BCE + Aux losses
 # - keeps scheduler/optimizer structure + EMA model for better mIoU
 
-# trainer_PointNetOnly_Local3x3
+# trainer_PointNetOnly_ClassAlpha
 import torch
 torch.set_float32_matmul_precision('high')
 import torch._dynamo
@@ -21,12 +21,14 @@ import os.path as osp
 import numpy as np
 from torch.optim.lr_scheduler import SequentialLR, CosineAnnealingLR, StepLR, LambdaLR
 import copy  # EMA 用
+import json
+from lib.utils.classalpha_stats import AlphaMapStats
 
 from lib.utils.avgmeter import *
 from lib.utils.warmupLR import *   # (互換性のために import のみ)
 from lib.utils.ioueval import *
 from lib.dataset.Parser_PointNetOnly import Parser
-from lib.models.SJNet3_PointNetOnly_Local3x3 import SJNet3_PointNetOnly_Local3x3
+from lib.models.SJNet3_PointNetOnly_ClassAlpha import SJNet3_PointNetOnly_ClassAlpha
 from lib.losses import *           # Lovasz_softmax / Depth_Loss など
 
 
@@ -126,6 +128,8 @@ def apply_polarmix(in_vol, proj_mask, proj_labels, paste_mask):
 
 class Trainer():
     def __init__(self, ARCH, DATA, datadir, logdir, logger, pretrained=None, use_mps=True, resume=None):
+        if pretrained is not None or resume is not None:
+            raise ValueError("H4 starts from scratch; pretrained/resume are not accepted")
         self.ARCH = ARCH
         self.DATA = DATA
         self.datadir = datadir
@@ -159,7 +163,7 @@ class Trainer():
         model_py_path = osp.join('lib', 'models', f"{model_name}.py")
         dataset_name = 'SemanticKitti_PointNetOnly.py'
         parser_name = 'Parser_PointNetOnly.py'
-        trainer_name = 'trainer_PointNetOnly_Local3x3.py'
+        trainer_name = 'trainer_PointNetOnly_ClassAlpha.py'
         dataset_py_path = osp.join('lib', 'dataset', dataset_name)
         parser_py_path = osp.join('lib', 'dataset', parser_name)
 
@@ -209,12 +213,13 @@ class Trainer():
                          (self.loss_w.data.cpu().numpy().tolist(),))
 
         # Model
-        if model_name != "SJNet3_PointNetOnly_Local3x3":
+        if model_name != "SJNet3_PointNetOnly_ClassAlpha":
             raise ValueError(
-                f"trainer_PointNetOnly_Local3x3 requires model.name=SJNet3_PointNetOnly_Local3x3, got {model_name}"
+                f"trainer_PointNetOnly_ClassAlpha requires model.name=SJNet3_PointNetOnly_ClassAlpha, got {model_name}"
             )
         self.expected_in_channels = int(self.ARCH["model"].get("in_channels", 17))
-        self.model = SJNet3_PointNetOnly_Local3x3(
+        self.model = SJNet3_PointNetOnly_ClassAlpha(
+            alpha_mode=self.ARCH["model"].get("alpha_mode", "soft"),
             in_channels=self.expected_in_channels,
             nclasses=self.parser.get_n_classes(),
             drop=self.ARCH["model"].get("dropout", 0.5)  
@@ -344,6 +349,7 @@ class Trainer():
         self.w_lovasz = 0.50
         self.w_boundary = 0.20
         self.w_paste = 0.00
+        self._alpha_epoch = self.start_epoch
 
     def _build_ema_model(self):
         self.ema_model = copy.deepcopy(self.model)
@@ -367,6 +373,9 @@ class Trainer():
                 if (not torch.is_floating_point(v)) or (not torch.is_floating_point(ema_v)):
                     esd[k] = v.detach()
                     continue
+                if k.split(".")[-1] == "class_alpha":
+                    ema_v.copy_(v)
+                    continue
                 # 通常の EMA 更新
                 ema_v.mul_(self.ema_decay).add_(v.detach(), alpha=1.0 - self.ema_decay)
             self.ema_model.load_state_dict(esd)
@@ -410,6 +419,7 @@ class Trainer():
         # train & validate
         for epoch in range(self.start_epoch,
                            self.ARCH["train"]["max_epochs"]):
+            self._alpha_epoch = epoch
             
 
             decay_start = 50  # 減衰を開始するエポック
@@ -702,6 +712,8 @@ class Trainer():
         eval_model = self.ema_model if (self.use_ema and
                                         self.ema_model is not None) else model
         eval_model.eval()
+        alpha_model = eval_model.module if self.multi_gpu else eval_model
+        alpha_stats = AlphaMapStats(alpha_model.alpha_mode)
         evaluator.reset()
 
         with torch.no_grad():
@@ -737,6 +749,7 @@ class Trainer():
                     )
 
                 outs = eval_model(in_vol17)
+                alpha_stats.update(outs['alpha_map'], proj_mask_exp, outs['stage1_logits'])
 
                 loss = self._mix_losses(outs, proj_labels, boundary_gt, proj_mask,paste_mask=None)
                 losses.update(loss.item(), in_vol.size(0))
@@ -756,4 +769,19 @@ class Trainer():
         for cid, jacc in enumerate(class_iou):
             self.logger.info('IoU class {i} [{name}] = {j:.3f}'.format(
                 i=cid, name=class_func(cid), j=jacc))
+        self.last_alpha_stats = alpha_stats.summary()
+        self._log_alpha_stats(self.last_alpha_stats, acc_v.item(), iou_v.item())
         return acc_v.item(), iou_v.item(), losses.avg
+
+    def _log_alpha_stats(self, stats, accuracy, miou):
+        record = dict(epoch=self._alpha_epoch, validation_accuracy=accuracy,
+                      validation_miou=miou, **stats)
+        self.logger.info("Validation alpha: " + json.dumps(record, sort_keys=True))
+        with open(osp.join(self.log, "alpha_validation.jsonl"), "a") as stream:
+            stream.write(json.dumps(record, sort_keys=True) + "\n")
+        for key in ("mean", "std", "min", "max"):
+            if stats[key] is not None:
+                self.writer.add_scalar("alpha/" + key, stats[key], self._alpha_epoch)
+        for key in ("histogram_pct", "alpha_usage_pct", "stage1_argmax_pct"):
+            for name, value in stats[key].items():
+                self.writer.add_scalar(f"alpha/{key}/{name}", value, self._alpha_epoch)

diff --git a/train_pointnet_only_local3x3.py b/train_pointnet_only_classalpha.py
index e45a5918..f52f9e15 100644
--- a/train_pointnet_only_local3x3.py
+++ b/train_pointnet_only_classalpha.py
@@ -15,7 +15,7 @@ from loguru import logger   #log library
 TRAINER_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "lib", "trainer")
 if TRAINER_DIR not in sys.path:
   sys.path.insert(0, TRAINER_DIR)
-from trainer_PointNetOnly_Local3x3 import Trainer
+from trainer_PointNetOnly_ClassAlpha import Trainer
 
 
 # loguru: https://github.com/Delgan/loguru
@@ -27,7 +27,7 @@ def set_logger(log_path):
     return logger
 
 if __name__ == '__main__':
-  parser = argparse.ArgumentParser("./train_pointnet_only_local3x3.py", allow_abbrev=False)
+  parser = argparse.ArgumentParser("./train_pointnet_only_classalpha.py", allow_abbrev=False)
   parser.add_argument(
       '--dataset', '-d',
       type=str,
@@ -69,18 +69,24 @@ if __name__ == '__main__':
   )
   parser.add_argument(
       '--smoke_batches', type=int, default=0,
-      help='Run 1-10 training batches and one validation batch, then stop without checkpoints.'
+      help='Use 3 for three training batches and one validation batch; 0 for full training.'
   )
   parser.add_argument(
       '--smoke_train_only', action='store_true',
       help='Smoke only: use training frames for eval-path checks when validation caches are unavailable.'
   )
+  parser.add_argument('--alpha_mode', choices=('global', 'hard', 'soft'), default=None,
+                      help='Override model.alpha_mode and save the effective config.')
   FLAGS, unparsed = parser.parse_known_args()       #引数を解析
 
   if unparsed:
     parser.error(f"Unrecognized arguments: {' '.join(unparsed)}")
-  if FLAGS.smoke_batches < 0 or FLAGS.smoke_batches > 10:
-    parser.error("--smoke_batches must be between 0 (full training) and 10")
+  if FLAGS.pretrained is not None or FLAGS.resume is not None:
+    parser.error("H4 starts from scratch; pretrained/resume are not accepted")
+  if FLAGS.smoke_train_only:
+    parser.error("H4 smoke requires the configured validation split")
+  if FLAGS.smoke_batches not in (0, 3):
+    parser.error("--smoke_batches must be 0 (full training) or 3 (bounded smoke)")
   if FLAGS.smoke_batches and (FLAGS.resume or FLAGS.pretrained):
     parser.error("Smoke tests must start from scratch")
   if FLAGS.smoke_train_only and not FLAGS.smoke_batches:
@@ -114,16 +120,21 @@ if __name__ == '__main__':
   # open arch config file
   try:
     logger.info("Opening arch config file %s" % FLAGS.arch_cfg)     #開いた YAML の内容を読み込み、Python の辞書やリストなどの構造に変換する。
-    ARCH = yaml.safe_load(open(FLAGS.arch_cfg, 'r'))
+    with open(FLAGS.arch_cfg, 'r') as stream:
+      ARCH = yaml.safe_load(stream)
   except Exception as e:
     logger.warning(e)
     logger.warning("Error opening arch yaml file.")
     raise SystemExit(1)
 
+  if FLAGS.alpha_mode is not None:
+    ARCH['model']['alpha_mode'] = FLAGS.alpha_mode
+
   # open data config file
   try:
     logger.info("Opening data config file %s" % FLAGS.data_cfg)
-    DATA = yaml.safe_load(open(FLAGS.data_cfg, 'r'))
+    with open(FLAGS.data_cfg, 'r') as stream:
+      DATA = yaml.safe_load(stream)
   except Exception as e:
     logger.warning(e)
     logger.warning("Error opening data yaml file.")
@@ -142,7 +153,8 @@ if __name__ == '__main__':
   # easier). Also, standardize name to be able to open it later
   try:
     logger.info("Copying files to %s for further reference." % FLAGS.log)     #実行時の設定を保存するため、yamlファイルをログディレクトリにコピー。
-    copyfile(FLAGS.arch_cfg, FLAGS.log + "/arch_cfg.yaml")
+    with open(FLAGS.log + "/arch_cfg.yaml", "w") as stream:
+      yaml.safe_dump(ARCH, stream, sort_keys=False)
     copyfile(FLAGS.data_cfg, FLAGS.log + "/data_cfg.yaml")
   except Exception as e:
     logger.warning(e)
@@ -159,7 +171,7 @@ if __name__ == '__main__':
   trainer = Trainer(ARCH, trainer_data, FLAGS.dataset, FLAGS.log, logger, FLAGS.pretrained, ARCH['model']['use_mps'], FLAGS.resume)
   try:
     if FLAGS.smoke_batches:
-      from smoke_PointNetOnly_Local3x3 import run_smoke_test
+      from smoke_PointNetOnly_ClassAlpha import run_smoke_test
       run_smoke_test(trainer, FLAGS.smoke_batches, train_only=FLAGS.smoke_train_only)
     else:
       trainer.train()

diff --git a/config/arch/sjnet_pointnet17_local3x3.yaml b/config/arch/sjnet_pointnet17_classalpha.yaml
index 7e0383d6..6f4feabf 100644
--- a/config/arch/sjnet_pointnet17_local3x3.yaml
+++ b/config/arch/sjnet_pointnet17_classalpha.yaml
@@ -25,7 +25,8 @@ train:
 # backbone parameters
 ################################################################################
 model:
-  name: "SJNet3_PointNetOnly_Local3x3"
+  name: "SJNet3_PointNetOnly_ClassAlpha"
+  alpha_mode: soft
   in_channels: 17
   dropout: 0.3
   bn_d: 0.01
```

## Appendix: Preserved Source Hashes

```text
1e0e7aee7faa4bae3724cdfbb3ed7ba418c069b34e3d5c3311f2f2517c8c911c  train_pointnet_only.py
6f4b3225ec575548a4737d504e97800ddc3d4ac36904fc532f601ecd61e44d48  train_pointnet_only_local3x3.py
4ea53f53045b258a6935f1517aeba2895f84efe4b3bdab3a407d93bc93d6a0b7  train_pointnet_only_gated_local3x3.py
646abdeba98e61f4cd30011049bc993c867e24246289047166b681e3bcb050d4  lib/models/SJNet3_PointNetOnly.py
3b9a6bffca0b781e74cdd7612d872e6e6e48c711d121b5e904aa30b3f6796e8a  lib/models/SJNet3_PointNetOnly_Local3x3.py
63a6374be831c2e9c15565f074d9262c2d674c15e53ff414a485437a3a50ebc5  lib/models/SJNet3_PointNetOnly_GatedLocal3x3.py
45d37e6d743eb9cab17c412c1dd53402c560efa4d6bfab812e5dbd55a21e3c35  lib/trainer/trainer_PointNetOnly.py
12c9cf8936b787d77beb319bb99c3f3b30a8f04942187f47f907d68a81d8d072  lib/trainer/trainer_PointNetOnly_Local3x3.py
7b4a7a8daed64e20cdeca5ed3c9ebf5ea933b1e1966fff79056b4eeb8bafcc8f  lib/trainer/trainer_PointNetOnly_GatedLocal3x3.py
ca0977d0442afe613aeda0d14a048fbe9e38f938ad86bb20b917cdf196c7c217  lib/trainer/smoke_PointNetOnly.py
f6753a016272fae5efea94883070cb11c82c782cbf8d288f7da84e826410354c  lib/trainer/smoke_PointNetOnly_Local3x3.py
c186b431d6811728f3faf73bb8765840de1aee57039155d9cba53dd129329cf6  lib/trainer/smoke_PointNetOnly_GatedLocal3x3.py
5b02979d25ca3b7e872ca3bf12c13ecff61c415b3db1a9fe0c519bdb670f48fe  lib/dataset/SemanticKitti_PointNetOnly.py
c8cc6e9b4bf0abc80a633d592e30b008364a01a971d71913ff3519432aa241b2  lib/dataset/Parser_PointNetOnly.py
bbac754adf706ed7331a3e72a354e3d527f7773b661d0aa5cddde6df4716f61a  config/arch/sjnet_pointnet17.yaml
67c643958f88d5ac18546e8f20a9dc26323ed556f2501775c8ae2c57171c0791  config/arch/sjnet_pointnet17_local3x3.yaml
a6fefb24598e78c45b644a619f0dac85c6d90656bc65d96c93aed399e5f0fa76  config/arch/sjnet_pointnet17_gated_local3x3.yaml
```
