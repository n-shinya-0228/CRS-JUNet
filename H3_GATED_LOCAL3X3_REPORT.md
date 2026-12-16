# H3: Pure H2 Local3x3 Ablation

Revision verified: 2026-10-07 (Asia/Tokyo).

H3 now uses the actual H2 training recipe unchanged. The only modeling change is
`x + context` -> `x + alpha * context`, where alpha is an unconstrained trainable
scalar initialized to 1.0. Lab-scheduler confirmation, the diagnostic-only
scheduler flag, and H3-specific early stopping have been removed.

**Formal training is enabled but was NOT started.** No actual training, backward,
optimizer update, real-data smoke test, or GPU test was run for this revision.
The formal log directory `logs/SJNet3_PointNetOnly_GatedLocal3x3_17ch` does not exist.

## Evidence and Scope

The source of truth is the existing H2 implementation, not an inferred recipe:

- `train_pointnet_only_local3x3.py`
- `lib/trainer/trainer_PointNetOnly_Local3x3.py`
- `config/arch/sjnet_pointnet17_local3x3.yaml`

H2's current arch config is byte-identical to
`logs/SJNet3_PointNetOnly_Local3x3_17ch/arch_cfg.yaml`.
The current `config/labels/semantic-kitti.yaml` is byte-identical to H2's
saved `data_cfg.yaml`. Both comparisons returned exit status 0.

H2's `used_files.txt` records the above entry/config, dataset `SemanticKitti`,
and no `--pretrained` or `--resume`. H2's actual log at line 20 records
`Lr: 3.000e-04 | Epoch: [0][0/9565]`; the other epoch-0 reports agree.
Thus YAML/base LR 0.003 must not be confused with the effective initial LR 0.0003.

H3's entry and Trainer were copied directly from H2, changing only the relevant
module/model names and retaining observation-only alpha logging. The config
changes only `model.name`. H1/H2 entry points, trainers, models, configs, and
shared Dataset/Parser were not edited (SHA-256 snapshot comparison passed).
H3's already implemented scalar-only model was also left unchanged in this revision.
No existing log, checkpoint, or PointNet cache was modified.

## Complete Training Comparison

| Condition | H2 Local3x3 | H3 Gated Local3x3 |
|---|---|---|
| Batch size | 2 | 2 |
| Optimizer | AdamW, all model parameters in one group | Identical; alpha belongs to that same group |
| Weight decay | 0.005 | 0.005 |
| Other optimizer arguments | PyTorch AdamW defaults | Same defaults, same environment |
| YAML/base LR | 0.003 | 0.003 |
| Effective initial LR | 0.0003 | 0.0003 |
| Maximum LR | 0.003 | 0.003 |
| Warmup method | LambdaLR, factor `0.1 + 0.9 * epoch / 3` | Identical |
| Warmup duration | 3 epochs | 3 epochs |
| Scheduler | SequentialLR: LambdaLR -> constant StepLR -> CosineAnnealingLR | Identical source |
| Constant phase | 0 epochs; gamma 1; milestones [3, 3] | Identical |
| Cosine duration | T_max = 97 epochs | 97 epochs |
| Minimum LR | eta_min = 0.00002 | 0.00002 |
| scheduler.step() | Once per epoch, after train_epoch, before validation | Identical |
| Maximum epochs | 100 | 100 |
| Early stopping | None | None |
| Main loss | Focal, gamma 1.0, ignore_index 0, coefficient 1 | Identical |
| Auxiliary losses | aux2 0.30, aux4 0.15, aux8 0.10 | Identical |
| Auxiliary decay | aux2/4 linearly reach 0 over loop epochs 50..60; stay 0 thereafter | Identical |
| Lovasz | Coefficient 0.50, ignore 0 | Identical |
| Boundary | Masked BCEWithLogitsLoss, coefficient 0.20 | Identical |
| Paste loss | Coefficient 0.00 | 0.00 |
| Class weights | Remap/sum DATA.content, normalize, reciprocal with epsilon 0.01, cap 20, ignored class 0 -> 0 | Identical code and DATA |
| Augmentation | Uniform azimuth roll; horizontal flip p=0.5; feature-cell dropout p=0.5 with drop rate 0.10 | Identical shared Dataset |
| Copy-Paste / PolarMix | OFF / OFF | OFF / OFF |
| Dropout | 0.3 | 0.3 |
| Seed | torch.manual_seed(0), np.random.seed(0) | Identical |
| cuDNN flags | deterministic=True; on CUDA benchmark=True, fastest=True | Identical |
| EMA | Enabled by default, decay 0.99; update after every optimizer step; used for validation | Identical |
| Training AMP | CUDA bfloat16 autocast + torch.amp.GradScaler('cuda') | Identical |
| Validation precision | FP32, without autocast | Identical |
| Gradient clipping | max_norm 5.0 | 5.0 |
| Validation/reporting | Validation every epoch; batch report every 3000 batches | Identical |
| Checkpoint selection | Strict `iou_v > best_val_iou`, initial best 0.0; no min_delta | Identical |
| Checkpoint contents | best_val.path: epoch, optim, scheduler, model; with EMA, model and model_ema use EMA state | Identical, including alpha in H3 state |
| Initialization for intended run | From scratch, no pretrained/resume | Same |
| Data and splits | Same Parser/Dataset, semantic-kitti.yaml, PointNet caches | Same |
| Loader settings | workers 4, pin_memory, persistent_workers, prefetch_factor 4; train shuffle/drop_last enabled | Identical |
| Input | 16 PointNet features + 1 mask; 512 x 512 | Identical |
| Evaluation correction | Existing height-based correction | Identical |

Class weights in H2's real log, learning IDs 0..19:

```text
[0.0, 19.008569717407227, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
 20.0, 4.789350509643555, 20.0, 6.496752738952637, 20.0,
 7.008383274078369, 12.141926765441895, 3.6125195026397705,
 20.0, 11.345297813415527, 20.0, 20.0]
```

The probability denominator is `content.sum() + 1e-6`, also copied unchanged.
Feature dropout leaves target labels intact, and the shared Dataset keeps the
same discarded RNG draw as H2. No extra Python random seed, worker_init_fn, or
DataLoader generator was introduced. This preserves H2's seed handling; it does
not promise fully deterministic CUDA runs. Existing checkpoint behavior, including
the absence of an automatic latest checkpoint, is preserved.

## Only Model Difference

```python
self.context_scale = nn.Parameter(torch.tensor(1.0))

def forward(self, x, mask):
    x = x * mask
    context = self.act(self.norm(self.conv(x)))
    return (x + self.context_scale * context) * mask
```

No sigmoid, clamp, extra convolution, or independent optimizer/LR is added.
The original RingConv2d, InstanceNorm2d, ReLU, and input/output masking are unchanged.
Parameter counts: H2 = 28,873,322; H3 = 28,873,323; difference = +1.
All common initial model weights are exactly equal under seed 0.

The only extra Trainer operations record online/EMA alpha at initialization,
training start, validation, best checkpoint, and training end:
`context_scale` and `context_scale_ema` TensorBoard tags.
They only detach/read the scalar and write logs; they do not change the objective,
scheduler, optimizer groups, random number stream, stopping, or checkpoint selection.

## Verification Without Training

Executed:

```bash
.venv/bin/python -B -m unittest discover -s tests \
  -p 'test_pointnet_only_gated_local3x3.py' -k Parity -v
```

Result: **10 tests passed**. They verify:

- Config equality except model.name.
- Entire entry-point AST equality except module/program names.
- Entire Trainer AST equality except model/module names and alpha logging.
- Individual loss, batch-loop, EMA, and scheduler parity.
- Model AST equality after the one scalar addition and residual multiplication.
- Identical common initial weights, scalar initial value/shape, and +1 parameter.
- Absence of lab guards and H3-specific early stopping.
- Formal CLI accepts the recipe with the real Trainer replaced by a mock.
- The obsolete diagnostic flag is rejected.
- Online and EMA alpha logging is distinguished.

The CLI test creates temporary config copies only under a temporary directory;
the real Trainer is never constructed and its train method is never run.
The existing H2-style YAML open calls emit ResourceWarnings in that test;
they are inherited unchanged and did not fail the tests.

Syntax compilation of all five H3 Python files passed, using temporary bytecode
outside the source tree. H1/H2/shared-file preservation hashes matched.
Gradient/backward unit tests and full-resolution CUDA tests remain available
but were deliberately NOT executed for this request.

## Historical Smoke Artifacts

The existing 20261007 H3 smoke directory was left untouched:

`logs/SJNet3_PointNetOnly_GatedLocal3x3_17ch_smoke_20261007/`

Those artifacts used the superseded provisional recipe (max LR 0.002, warmup 5,
max epochs 70). They are historical diagnostics, NOT runtime verification or
training results for the current H2-matched recipe. No new smoke was run.

## Future Formal Command (Not Executed)

```bash
uv run python train_pointnet_only_gated_local3x3.py \
  --dataset SemanticKitti \
  --arch_cfg config/arch/sjnet_pointnet17_gated_local3x3.yaml \
  --data_cfg config/labels/semantic-kitti.yaml \
  --log logs/SJNet3_PointNetOnly_GatedLocal3x3_17ch
```

No pretrained/resume arguments. The entry retains H2's existing-log protection
and optional CLI capabilities. No lab confirmation flag or recipe override is
required. Training remains unstarted pending a later explicit request.

## Git Diff

`git diff --stat` and `git diff --name-only` are empty because the H1/H2/H3
experiment files are untracked; no files were staged or committed. The following
is the actual pairwise `git diff --no-index <H2 path> <H3 path>` output for the
four relevant files (exit 1 denotes differences, not a command failure).

```diff
diff --git a/config/arch/sjnet_pointnet17_local3x3.yaml b/config/arch/sjnet_pointnet17_gated_local3x3.yaml
index 7e0383d6..813faaf6 100644
--- a/config/arch/sjnet_pointnet17_local3x3.yaml
+++ b/config/arch/sjnet_pointnet17_gated_local3x3.yaml
@@ -25,7 +25,7 @@ train:
 # backbone parameters
 ################################################################################
 model:
-  name: "SJNet3_PointNetOnly_Local3x3"
+  name: "SJNet3_PointNetOnly_GatedLocal3x3"
   in_channels: 17
   dropout: 0.3
   bn_d: 0.01

diff --git a/train_pointnet_only_local3x3.py b/train_pointnet_only_gated_local3x3.py
index e45a5918..08e9bb8b 100644
--- a/train_pointnet_only_local3x3.py
+++ b/train_pointnet_only_gated_local3x3.py
@@ -15,7 +15,7 @@ from loguru import logger   #log library
 TRAINER_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "lib", "trainer")
 if TRAINER_DIR not in sys.path:
   sys.path.insert(0, TRAINER_DIR)
-from trainer_PointNetOnly_Local3x3 import Trainer
+from trainer_PointNetOnly_GatedLocal3x3 import Trainer
 
 
 # loguru: https://github.com/Delgan/loguru
@@ -27,7 +27,7 @@ def set_logger(log_path):
     return logger
 
 if __name__ == '__main__':
-  parser = argparse.ArgumentParser("./train_pointnet_only_local3x3.py", allow_abbrev=False)
+  parser = argparse.ArgumentParser("./train_pointnet_only_gated_local3x3.py", allow_abbrev=False)
   parser.add_argument(
       '--dataset', '-d',
       type=str,
@@ -159,7 +159,7 @@ if __name__ == '__main__':
   trainer = Trainer(ARCH, trainer_data, FLAGS.dataset, FLAGS.log, logger, FLAGS.pretrained, ARCH['model']['use_mps'], FLAGS.resume)
   try:
     if FLAGS.smoke_batches:
-      from smoke_PointNetOnly_Local3x3 import run_smoke_test
+      from smoke_PointNetOnly_GatedLocal3x3 import run_smoke_test
       run_smoke_test(trainer, FLAGS.smoke_batches, train_only=FLAGS.smoke_train_only)
     else:
       trainer.train()

diff --git a/lib/models/SJNet3_PointNetOnly_Local3x3.py b/lib/models/SJNet3_PointNetOnly_GatedLocal3x3.py
index d10721c0..6478dbee 100644
--- a/lib/models/SJNet3_PointNetOnly_Local3x3.py
+++ b/lib/models/SJNet3_PointNetOnly_GatedLocal3x3.py
@@ -1,4 +1,4 @@
-"""H2: one masked residual polar context block before the unchanged H1 stem."""
+"""H3: H2 local context with one unconstrained learnable residual scalar."""
 
 import torch
 import torch.nn as nn
@@ -10,20 +10,21 @@ from .SJNet3_PointNetOnly import (
 )
 
 
-class PointNetLocalContext(nn.Module):
+class GatedPointNetLocalContext(nn.Module):
     def __init__(self, channels=16):
         super().__init__()
         self.conv = RingConv2d(channels, channels, kernel_size=3, stride=1, bias=False)
         self.norm = nn.InstanceNorm2d(channels, affine=True)
         self.act = nn.ReLU(inplace=True)
+        self.context_scale = nn.Parameter(torch.tensor(1.0))
 
     def forward(self, x, mask):
         x = x * mask
         context = self.act(self.norm(self.conv(x)))
-        return (x + context) * mask
+        return (x + self.context_scale * context) * mask
 
 
-class SJNet3_PointNetOnly_Local3x3(nn.Module):
+class SJNet3_PointNetOnly_GatedLocal3x3(nn.Module):
     """
     Lighter defaults:
       - aspp_out: 384 -> 256
@@ -49,7 +50,7 @@ class SJNet3_PointNetOnly_Local3x3(nn.Module):
 
         if self.in_channels != 17:
             raise ValueError(
-                f"SJNet3_PointNetOnly_Local3x3 expects 17 channels "
+                f"SJNet3_PointNetOnly_GatedLocal3x3 expects 17 channels "
                 f"(16 PointNet + 1 mask), got {self.in_channels}"
             )
 
@@ -118,7 +119,7 @@ class SJNet3_PointNetOnly_Local3x3(nn.Module):
         self.final_logits = nn.Conv2d(base_ch, nclasses, 1)
 
         # Build after the backbone to preserve its seeded H1 initialization.
-        self.local_context = PointNetLocalContext(self.feature_channels)
+        self.local_context = GatedPointNetLocalContext(self.feature_channels)
 
     def forward(self, x):
         if x.ndim != 4 or x.shape[1] != self.in_channels:

diff --git a/lib/trainer/trainer_PointNetOnly_Local3x3.py b/lib/trainer/trainer_PointNetOnly_GatedLocal3x3.py
index 471ea9e1..5bb48068 100644
--- a/lib/trainer/trainer_PointNetOnly_Local3x3.py
+++ b/lib/trainer/trainer_PointNetOnly_GatedLocal3x3.py
@@ -4,7 +4,7 @@
 # - combines CE/Focal + Lovasz (optional) + Boundary BCE + Aux losses
 # - keeps scheduler/optimizer structure + EMA model for better mIoU
 
-# trainer_PointNetOnly_Local3x3
+# trainer_PointNetOnly_GatedLocal3x3
 import torch
 torch.set_float32_matmul_precision('high')
 import torch._dynamo
@@ -26,7 +26,7 @@ from lib.utils.avgmeter import *
 from lib.utils.warmupLR import *   # (互換性のために import のみ)
 from lib.utils.ioueval import *
 from lib.dataset.Parser_PointNetOnly import Parser
-from lib.models.SJNet3_PointNetOnly_Local3x3 import SJNet3_PointNetOnly_Local3x3
+from lib.models.SJNet3_PointNetOnly_GatedLocal3x3 import SJNet3_PointNetOnly_GatedLocal3x3
 from lib.losses import *           # Lovasz_softmax / Depth_Loss など
 
 
@@ -159,7 +159,7 @@ class Trainer():
         model_py_path = osp.join('lib', 'models', f"{model_name}.py")
         dataset_name = 'SemanticKitti_PointNetOnly.py'
         parser_name = 'Parser_PointNetOnly.py'
-        trainer_name = 'trainer_PointNetOnly_Local3x3.py'
+        trainer_name = 'trainer_PointNetOnly_GatedLocal3x3.py'
         dataset_py_path = osp.join('lib', 'dataset', dataset_name)
         parser_py_path = osp.join('lib', 'dataset', parser_name)
 
@@ -209,12 +209,12 @@ class Trainer():
                          (self.loss_w.data.cpu().numpy().tolist(),))
 
         # Model
-        if model_name != "SJNet3_PointNetOnly_Local3x3":
+        if model_name != "SJNet3_PointNetOnly_GatedLocal3x3":
             raise ValueError(
-                f"trainer_PointNetOnly_Local3x3 requires model.name=SJNet3_PointNetOnly_Local3x3, got {model_name}"
+                f"trainer_PointNetOnly_GatedLocal3x3 requires model.name=SJNet3_PointNetOnly_GatedLocal3x3, got {model_name}"
             )
         self.expected_in_channels = int(self.ARCH["model"].get("in_channels", 17))
-        self.model = SJNet3_PointNetOnly_Local3x3(
+        self.model = SJNet3_PointNetOnly_GatedLocal3x3(
             in_channels=self.expected_in_channels,
             nclasses=self.parser.get_n_classes(),
             drop=self.ARCH["model"].get("dropout", 0.5)  
@@ -344,6 +344,19 @@ class Trainer():
         self.w_lovasz = 0.50
         self.w_boundary = 0.20
         self.w_paste = 0.00
+        self._alpha_log_step = self.start_epoch
+        self._log_context_scale("initialization", self.start_epoch)
+
+    def _log_context_scale(self, stage, step):
+        model = self.model.module if self.multi_gpu else self.model
+        alpha = model.local_context.context_scale.detach().item()
+        self.logger.info(f"Context scale alpha: {alpha:.8f} [{stage}, online]")
+        self.writer.add_scalar("context_scale", alpha, step)
+        if self.use_ema and self.ema_model is not None:
+            ema = self.ema_model.module if self.multi_gpu else self.ema_model
+            ema_alpha = ema.local_context.context_scale.detach().item()
+            self.logger.info(f"Context scale alpha: {ema_alpha:.8f} [{stage}, EMA/evaluation]")
+            self.writer.add_scalar("context_scale_ema", ema_alpha, step)
 
     def _build_ema_model(self):
         self.ema_model = copy.deepcopy(self.model)
@@ -396,6 +409,7 @@ class Trainer():
         return loss
 
     def train(self):
+        self._log_context_scale("training start", self.start_epoch)
         best_train_iou = 0.0
         best_val_iou = 0.0
 
@@ -410,6 +424,7 @@ class Trainer():
         # train & validate
         for epoch in range(self.start_epoch,
                            self.ARCH["train"]["max_epochs"]):
+            self._alpha_log_step = epoch
             
 
             decay_start = 50  # 減衰を開始するエポック
@@ -483,8 +498,10 @@ class Trainer():
                         state['model'] = self.ema_model.state_dict()
 
                     torch.save(state, osp.join(self.log, 'best_val.path'))
+                    self._log_context_scale("best checkpoint", epoch)
                 self.logger.info("*" * 80)
 
+        self._log_context_scale("training end", self._alpha_log_step)
         self.logger.info('Finished Training')
         return
 
@@ -756,4 +773,5 @@ class Trainer():
         for cid, jacc in enumerate(class_iou):
             self.logger.info('IoU class {i} [{name}] = {j:.3f}'.format(
                 i=cid, name=class_func(cid), j=jacc))
+        self._log_context_scale("after validation", self._alpha_log_step)
         return acc_v.item(), iou_v.item(), losses.avg
```
