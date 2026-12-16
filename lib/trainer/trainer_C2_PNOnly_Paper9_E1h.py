"""E-PN.1e epoch loop and AMP, E-PN.1g cached input path, dual EMA validation."""
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
import math
import time

import torch

from trainer_C2_PointNetOnly import Trainer as BaseTrainer, SMALL_CLASSES
from trainer_C2_PNOnly_Paper9 import NineCounts, CLASSES
from trainer_C2_PNOnly_Paper9_E1f import atomic, restore_rng, rng_state, jsonfile
from trainer_C2_PNOnly_Paper9_E1g import Trainer as PartialTrainer, StopAfterCheckpoint
from lib.utils.ioueval import iouEval
from lib.utils.raw_point_copy_paste_e0c import stable_seed


def aux_weights(epoch):
    ratio = min(1., max(0., (60 - epoch) / 10))
    return dict(aux2=.30 * ratio, aux4=.15 * ratio, aux8=.10)


def predictions(logits, height):
    off = logits.argmax(1)
    on = off.clone()
    low = height * 5.0 + 1.0 < -.8
    on[(off == 7) & low] = 2
    on[(off == 8) & low] = 3
    return off, on


def metrics(evaluator, class_func):
    miou, iou = evaluator.getIoU()
    tp, fp, fn = [v.long().tolist() for v in evaluator.getStats()]
    riders = {}
    for i in (2, 3, 7, 8):
        positive, actual = tp[i] + fp[i], tp[i] + fn[i]
        riders[class_func(i)] = dict(tp=tp[i], fp=fp[i], fn=fn[i], iou=iou[i].item(),
                                     precision=tp[i]/positive if positive else None,
                                     recall=tp[i]/actual if actual else None)
    return dict(miou=miou.item(), accuracy=evaluator.getacc().item(),
                small_miou=iou[SMALL_CLASSES].mean().item(),
                cp5_miou=iou[list(CLASSES[:5])].mean().item(),
                cp9_miou=iou[list(CLASSES)].mean().item(),
                class_iou={class_func(i): v for i, v in enumerate(iou.tolist())}, riders=riders)


class Trainer(PartialTrainer):
    # The original epoch loop updates EarlyStopping before saving and stops only after saving.
    _update_ema = BaseTrainer._update_ema

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scaler = torch.amp.GradScaler("cuda")
        self.primary = self.ARCH["evaluation_primary_mode"]
        if self.primary not in ("height_off", "height_on"):
            raise ValueError(self.primary)
        self.checking = False

    def train(self):
        if not self.early_stopping.should_stop(self.start_epoch - 1):
            BaseTrainer.train(self)

    @torch.no_grad()
    def validate(self, val_loader, model, evaluator, class_func):
        if evaluator.ignore.tolist() != [0] or not self.use_ema:
            raise ValueError("Expected EMA validation with ignore 0")
        self.ema_model.eval()
        evaluator.reset()
        corrected = iouEval(20, self.device, [0])
        keys = ("main", "aux2", "aux4", "aux8", "lovasz", "boundary")
        weights = dict(main=1., **aux_weights(self.current_epoch), lovasz=self.w_lovasz,
                       boundary=self.w_boundary, paste=self.w_paste)
        totals = torch.zeros(8, device=self.device, dtype=torch.float64)
        started = time.perf_counter()
        n = batches = 0
        events = []
        # Observe the existing loss modules only inside no_grad validation.
        components = []
        def capture(module, args, value):
            components.append(value)

        with ExitStack() as stack:
            for module in (self.criterion_main, self.lovasz, self.boundary_criterion):
                stack.callback(module.register_forward_hook(capture).remove)
            for batch in val_loader:
                x, mask, labels, height = [batch[i].to(self.device) for i in (0, 1, 2, 8)]
                target = self._compute_boundary_gt(labels) * mask
                outputs = self.ema_model(torch.cat([x, mask], 1))
                components.clear()
                loss = self._mix_losses(outputs, labels, target, mask)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                if len(components) != len(keys) or outputs["logits"].dtype != torch.float32:
                    raise RuntimeError("Unexpected loss heads or validation precision")
                components[-1] = (components[-1] * mask).sum() / (mask.sum() + 1e-6)
                fixed = loss + (.30 - self.w_aux2)*components[1] + (.15 - self.w_aux4)*components[2]
                totals += torch.stack([loss, fixed, *components]).double() * len(labels)
                off, on = predictions(outputs["logits"], height)
                corrected.addBatch(on, labels)
                end.record()
                events.append((start, end))
                evaluator.addBatch(off, labels)
                if self.checking:
                    from evaluate_c2_pnonly_classalpha import final_pred
                    reference = BaseTrainer._mix_losses(self, outputs, labels, target, mask)
                    assert torch.equal(reference, loss)
                    assert torch.equal(off, outputs["logits"].argmax(1))
                    assert torch.equal(on, final_pred(outputs["logits"], height))
                    assert corrected.conf_matrix.data_ptr() != evaluator.conf_matrix.data_ptr()
                    assert torch.equal(components[0], self.criterion_main(outputs["logits"], labels))
                n += len(labels)
                batches += 1
        if not self.checking and (n, batches) != (4071, 2036):
            raise RuntimeError(f"Incomplete validation {n}, {batches}")
        total, fixed, *parts = (totals / n).tolist()
        raw = dict(zip(keys, parts))
        if not math.isclose(sum(weights[k]*v for k, v in raw.items()), total, rel_tol=2e-6):
            raise ValueError("Loss components disagree with total")
        off_stats, on_stats = metrics(evaluator, class_func), metrics(corrected, class_func)
        main = off_stats if self.primary == "height_off" else on_stats
        extra = sum(start.elapsed_time(end) for start, end in events) / 1000
        row = dict(epoch=self.current_epoch, evaluation_primary_mode=self.primary, **main,
                   **{k+"_height_on": v for k,v in on_stats.items()},
                   height_off=off_stats, loss=total, loss_main=raw["main"], loss_fixed_aux=fixed,
                   loss_components=raw, loss_weights=weights, aux_weights=aux_weights(self.current_epoch),
                   validation_seconds=time.perf_counter()-started, diagnostic_gpu_seconds=extra,
                   validation_scans=n, validation_batches=batches)
        json.dumps(row, allow_nan=False)
        self.last_metrics, self.last_class_iou = row, main["class_iou"]
        for key, value in row.items():
            if isinstance(value, (float, int)):
                self.writer.add_scalar("validation/"+key, value, self.current_epoch)
        for key, value in raw.items():
            self.writer.add_scalar("validation/loss_"+key, value, self.current_epoch)
        for key, value in self.last_class_iou.items():
            self.writer.add_scalar("validation/class_iou/"+key, value, self.current_epoch)
        self.logger.info("Epoch {} height OFF mIoU {:.6f} ON {:.6f} loss {:.6f}",
                         self.current_epoch, off_stats["miou"], on_stats["miou"], total)
        return main["accuracy"], main["miou"], total

    def train_epoch(self, train_loader, model, optimizer, epoch, evaluator, color_fn, report=3000, *, limit=None):
        if self.build_smoke_samples and limit is None:
            raise ValueError("Smoke cache generation requires a bounded batch count")
        self.current_epoch = self.raw.epoch = epoch
        weights = aux_weights(epoch)
        self.w_aux2, self.w_aux4, self.w_aux8 = (weights[k] for k in ("aux2", "aux4", "aux8"))
        self.logger.info("E-PN.1h epoch {} auxiliary weights {}", epoch, weights)
        self.tic = time.perf_counter()
        self.epoch_lr = optimizer.param_groups[0]["lr"]
        self.batch_index = 0
        for selected in self.selected.values():
            selected.clear()
        self.exhaust.clear()
        model.train()
        evaluator.reset()
        train_loader.generator.manual_seed(stable_seed(epoch, 0, "scan_order"))
        counts, order, regeneration = NineCounts(), hashlib.sha256(), Counter()
        diagnostics = []
        loss_sum = accuracy_sum = iou_sum = 0.
        torch.cuda.reset_peak_memory_stats()
        skipped = 0
        warm_start = None
        for i, samples in enumerate(islice(train_loader, limit)):
            point, mask, label, height, paste = self._batch(samples, counts, order, regeneration)
            x = torch.cat((point, mask), 1)
            boundary = self._compute_boundary_gt(label) * mask
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(x)
                loss = self._mix_losses(outputs, label, boundary, mask, paste_mask=paste)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}, batch {i}")
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            if limit is not None:
                norm = model.point_context.local[0].conv.weight.grad.norm().item()
                if (not math.isfinite(total_norm.item()) or not 0 < norm < math.inf
                        or tuple(x.shape) != (2, 17, 512, 512) or not torch.isfinite(x).all()
                        or set(outputs) != {"logits", "aux2", "aux4", "aux8", "boundary"}
                        or any(tuple(v.shape) != (2, 1 if k == "boundary" else 20, 512, 512)
                               or not v.isfinite().all() for k, v in outputs.items())):
                    raise RuntimeError("Invalid smoke inputs, heads or gradients")
                diagnostics.append(dict(loss=loss.item(), ring_grad=norm, input=list(x.shape)))
            self.stepped = False
            self.scaler.step(optimizer)
            skipped += int(not self.stepped)
            self.scaler.update()
            self._update_ema()
            with torch.no_grad():
                preds = outputs["logits"].argmax(1)
                low = height * 5. + 1. < -.8
                preds[(preds == 7) & low] = 2
                preds[(preds == 8) & low] = 3
                evaluator.addBatch(preds, label)
                accuracy_sum += evaluator.getacc().item()
                iou_sum += evaluator.getIoU()[0].item()
                loss_sum += loss.item()
            if i % min(report, 500) == 0:
                self.logger.info("Epoch {} [{}/{}] loss {:.5f}, pasted objects {}",
                                 epoch, i, len(train_loader), loss.item(), counts.t["objects"])
            if i == 1:
                warm_start = time.perf_counter()
            if i == 0 and epoch == 0:
                jsonfile(self.root / "first_batch.json", dict(loss=loss.item(), optimizer_updated=self.stepped,
                    lr=self.epoch_lr, pasted=counts.t["objects"], allocated_GiB=torch.cuda.memory_allocated()/2**30,
                    reserved_GiB=torch.cuda.memory_reserved()/2**30, regeneration=dict(regeneration)))
            del outputs, loss, x, point, mask, label, height, paste, boundary, preds
        batches = counts.t["scans"] // 2
        if batches != (len(train_loader) if limit is None else limit) or not batches:
            raise RuntimeError("Incomplete training epoch")
        self.cover = self._donor_coverage(counts)
        regeneration["reuse_fraction"] = regeneration["cached_reused_cells"] / max(1, regeneration["observed_cells"])
        self.train_metrics = dict(accuracy=accuracy_sum / batches, miou=iou_sum / batches, loss=loss_sum / batches)
        self.raw_stats = dict(epoch=epoch, skipped_optimizer_steps=skipped,
                after_two_warmup_seconds_per_step=(time.perf_counter()-warm_start)/(batches-2) if batches > 2 else None,
                mean_step_seconds=(time.perf_counter()-self.tic)/batches, **counts.result(), successful_scan_histogram=counts.hist,
                class_rejections=counts.by_class_reject, application_rate=counts.t["successful_scans"] / counts.t["scans"],
                mean_per_object={k: counts.scores[k] / counts.t["objects"] if counts.t["objects"] else None
                                 for k in ("context", "overlap", "visibility")},
                three_per_attempt=counts.hist[3] / max(1, counts.t["attempted_scans"]),
                amp_scale_end=self.scaler.get_scale(), scan_order_sha256=order.hexdigest(),
                peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30, diagnostics=diagnostics,
                regeneration=dict(regeneration), aux_weights=weights, **self.exhaust)
        return self.train_metrics["accuracy"], self.train_metrics["miou"], self.train_metrics["loss"], 0.

    def _save_checkpoint(self, epoch, best_train_iou, best_val_iou, is_best=False):
        if is_best:
            return
        for name, key in (("best_val", "miou"), ("best_small", "small_miou"), ("best_cp9", "cp9_miou")):
            score = self.last_metrics[key]
            if name not in self.best or score > self.best[name]["score"]:
                self.best[name] = dict(metric=key, score=score, epoch=epoch)
        if epoch != len(self.history) or self.best["best_val"]["epoch"] != self.best_val_epoch:
            raise RuntimeError("Epoch or best checkpoint out of sync")
        record = dict(epoch=epoch, lr=self.epoch_lr, next_lr=self.optimizer.param_groups[0]["lr"],
                      epoch_seconds=time.perf_counter() - self.tic, train=self.train_metrics,
                      valid=self.last_metrics, cp=self.raw_stats, coverage=self.cover)
        self.history.append(json.loads(json.dumps(record, allow_nan=False)))
        state = dict(experiment="E-PN.1h", identity=self.identity, arch_cfg=self.ARCH, data_cfg=self.DATA,
                     model_name=self.ARCH["model"]["name"], context_mask=self.context_mask, epoch=epoch,
                     best_val_epoch=self.best_val_epoch, best_val_iou=best_val_iou, best_train_iou=best_train_iou,
                     early_stopping=self.early_stopping.state_dict(), model=self.model.state_dict(),
                     model_ema=self.ema_model.state_dict(), optim=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict(), rng=rng_state(),
                     best=self.best, history=self.history, selected={c: dict(v) for c,v in self.total_selected.items()},
                     successes={c: dict(v) for c,v in self.total_success.items()})
        atomic(self.root / "latest.path", lambda p: torch.save(state, p))
        self.publish(state)
        self.writer.add_scalar("epoch/seconds", record["epoch_seconds"], epoch)
        self.writer.flush()
        marker = self.root / "STOP_AFTER_CHECKPOINT"
        if marker.exists():
            marker.rename(self.root / f"stop_request_epoch_{epoch:02d}")
            raise StopAfterCheckpoint(epoch)

    def resume_latest(self):
        state = torch.load(self.root / "latest.path", map_location="cpu", weights_only=True, mmap=True)
        if (state["experiment"] != "E-PN.1h" or state["identity"] != self.identity or
                state["arch_cfg"] != self.ARCH or state["data_cfg"] != self.DATA or "model_train" in state):
            raise ValueError("Expected matching E-PN.1h latest checkpoint for resume")
        for obj, key in ((self.model, "model"), (self.ema_model, "model_ema"), (self.optimizer, "optim"),
                         (self.scheduler, "scheduler"), (self.scaler, "scaler"), (self.early_stopping, "early_stopping")):
            obj.load_state_dict(state[key])
        self.best_val_iou, self.best_train_iou = state["best_val_iou"], state["best_train_iou"]
        self.best_val_epoch = state["best_val_epoch"]
        self.start_epoch, self.history, self.best = state["epoch"] + 1, state["history"], state["best"]
        for c in CLASSES:
            self.total_selected[c] = Counter(state["selected"][c])
            self.total_success[c] = Counter(state["successes"][c])
            self.cumulative[c] = set(self.total_success[c])
        self.publish(state)
        restore_rng(state["rng"])

    def publish(self, state):
        super().publish(state)
        best_on = max(self.history, key=lambda r: r["valid"]["miou_height_on"])
        jsonfile(self.root / "best_height_on.json", dict(epoch=best_on["epoch"],
                 miou=best_on["valid"]["miou_height_on"]))
        if state["epoch"] == 29:
            jsonfile(self.root / "progress_after_30_epochs.json", dict(completed_epochs=30,
                     latest=self.history[-1]["valid"],
                     best=self.best, early_stopping=state["early_stopping"]))
