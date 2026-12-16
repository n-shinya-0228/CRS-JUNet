"""E-PN.1g. Inherit E-PN.1f placement, validation, EMA and checkpoint publication."""
from collections import Counter
import hashlib
from itertools import islice
import json
import math
import time

import torch

from trainer_C2_PNOnly_Paper9 import NineCounts, CLASSES
from trainer_C2_PNOnly_Paper9_E1f import Trainer as E1fTrainer, atomic, coverage, restore_rng, rng_state
from lib.utils.ioueval import iouEval
from lib.utils.pnonly_rawcp import augment
from lib.utils.raw_point_copy_paste_e0c import stable_seed


def aux_decay_factor(epoch):
    return max(0.0, min(1.0, (25 - epoch) / 15.0))


def aux_weights(epoch):
    factor = aux_decay_factor(epoch)
    return {"aux2": .30 * factor, "aux4": .15 * factor, "aux8": .10}


class StopAfterCheckpoint(Exception):
    """Requested through STOP_AFTER_CHECKPOINT, after all epoch exports finished."""


class Trainer(E1fTrainer):
    def __init__(self, *args, cache, build_smoke_samples=False):
        super().__init__(*args)
        self.cache = cache
        self.build_smoke_samples = build_smoke_samples
        self.comparing_losses = False

    def train(self):
        ignored = [i for i, weight in enumerate(self.loss_w) if weight < 1e-10]
        evaluator = iouEval(self.parser.get_n_classes(), self.device, ignored)
        for epoch in range(self.start_epoch, self.ARCH["train"]["max_epochs"]):
            self.writer.add_scalar("training/lr", self.optimizer.param_groups[0]["lr"], epoch)
            accuracy, miou, loss, update = self.train_epoch(
                self.parser.get_train_set(), self.model, self.optimizer, epoch, evaluator, None,
                report=self.ARCH["train"]["report_batch"])
            self.scheduler.step()
            for key, value in (("acc", accuracy), ("mIoU", miou), ("loss", loss), ("update_mean", update)):
                self.writer.add_scalar("training/" + key, value, epoch)
            acc_v, miou_v, loss_v = self.validate(self.parser.get_valid_set(), self.model, evaluator,
                                                  self.parser.get_xentropy_class_string)
            for key, value in (("acc", acc_v), ("mIoU", miou_v), ("loss", loss_v)):
                self.writer.add_scalar("validating/" + key, value, epoch)
            self.best_train_iou = max(self.best_train_iou, miou)
            if miou_v > self.best_val_iou:
                self.best_val_iou, self.best_val_epoch = miou_v, epoch
            self.early_stopping.update(miou_v, epoch)
            self.writer.add_scalar("validating/early_stopping_bad_epochs", self.early_stopping.bad_epochs, epoch)
            self._save_checkpoint(epoch, self.best_train_iou, self.best_val_iou)

    def _batch(self, samples, counts, order, regeneration):
        from lib.utils.epn1g_scan_cache import regenerate_cached

        inputs = []
        for sample in samples:
            scan_id = sample["scan_id"]
            order.update((scan_id + "\n").encode())
            original, packed = sample["points"], sample["packed"]
            if self.build_smoke_samples:
                self.cache.build(scan_id, original, packed, self.encoder)
            base = self.cache.load(scan_id, original, packed)
            started = time.perf_counter()
            self.prepare(sample)
            regeneration["raw_copy_paste_seconds"] += time.perf_counter() - started
            values, stats = regenerate_cached(sample, self.encoder, self.DATA["learning_map"], base)
            regeneration.update(stats)
            counts.t["paste_cells_before_aug"] += int(values[-1].sum())
            values, dropped = augment(values, sample["augmentation_seed"])
            counts.add(sample, values[-1], dropped)
            inputs.append(values)
        return [torch.stack(parts).to(self.device) for parts in zip(*inputs)]

    def _donor_coverage(self, counts):
        groups = {}
        for c in CLASSES:
            attempts, successes = self.selected[c], counts.usage[c]
            cls = counts.classes[str(c)]
            if successes - attempts or attempts.total() != cls["attempts"] or successes.total() != cls["objects"]:
                raise ValueError(f"Donor usage disagrees with CP statistics for class {c}")
            self.total_selected[c].update(attempts)
            self.total_success[c].update(successes)
            self.cumulative[c].update(successes)
            groups[str(c)] = coverage(len(self.groups[c]), attempts, successes,
                                      self.total_selected[c], self.total_success[c])
        total = {key: sum(group[key] for group in groups.values())
                 for key in groups[str(CLASSES[0])] if not key.endswith("pct")}
        total["coverage_pct"] = 100 * total["unique_success"] / total["registered"]
        total["cum_coverage_pct"] = 100 * total["cum_unique_success"] / total["registered"]
        groups["all"] = total
        return groups

    def train_epoch(self, train_loader, model, optimizer, epoch, evaluator, color_fn, report=3000, *, limit=None):
        if self.build_smoke_samples and limit is None:
            raise ValueError("Smoke cache generation requires a bounded batch count")
        self.current_epoch = self.raw.epoch = epoch
        weights = aux_weights(epoch)
        self.w_aux2, self.w_aux4, self.w_aux8 = (weights[k] for k in ("aux2", "aux4", "aux8"))
        self.logger.info("E-PN.1g epoch {} auxiliary weights {}", epoch, weights)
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
            self.scaler.step(optimizer)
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
            del outputs, loss, x, point, mask, label, height, paste, boundary, preds
        batches = counts.t["scans"] // 2
        if batches != (len(train_loader) if limit is None else limit) or not batches:
            raise RuntimeError("Incomplete training epoch")
        self.cover = self._donor_coverage(counts)
        regeneration["reuse_fraction"] = regeneration["cached_reused_cells"] / max(1, regeneration["observed_cells"])
        self.train_metrics = dict(accuracy=accuracy_sum / batches, miou=iou_sum / batches, loss=loss_sum / batches)
        self.raw_stats = dict(epoch=epoch, **counts.result(), successful_scan_histogram=counts.hist,
                class_rejections=counts.by_class_reject, application_rate=counts.t["successful_scans"] / counts.t["scans"],
                mean_per_object={k: counts.scores[k] / counts.t["objects"] if counts.t["objects"] else None
                                 for k in ("context", "overlap", "visibility")},
                three_per_attempt=counts.hist[3] / max(1, counts.t["attempted_scans"]),
                amp_scale_end=self.scaler.get_scale(), scan_order_sha256=order.hexdigest(),
                peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30, diagnostics=diagnostics,
                regeneration=dict(regeneration), aux_weights=weights, **self.exhaust)
        return self.train_metrics["accuracy"], self.train_metrics["miou"], self.train_metrics["loss"], 0.

    def _mix_losses(self, outs, labels, boundary_gt, proj_mask, paste_mask=None):
        loss = super()._mix_losses(outs, labels, boundary_gt, proj_mask, paste_mask=paste_mask)
        if self.comparing_losses:
            fixed = loss
            for head, delta in (("aux2", .30 - self.w_aux2), ("aux4", .15 - self.w_aux4)):
                if delta:
                    fixed = fixed + delta * self.criterion_main(outs[head].float(), labels)
            self.fixed_loss_total += fixed.double() * len(labels)
            self.fixed_loss_scans += len(labels)
        return loss

    def validate(self, *args, **kwargs):
        self.fixed_loss_total = torch.zeros((), device=self.device, dtype=torch.float64)
        self.fixed_loss_scans = 0
        self.comparing_losses = True
        try:
            result = super().validate(*args, **kwargs)
        finally:
            self.comparing_losses = False
        fixed = self.fixed_loss_total.item() / self.fixed_loss_scans
        if not math.isfinite(fixed):
            raise FloatingPointError("Nonfinite fixed-weight validation loss")
        self.last_metrics.update(loss_fixed_aux=fixed, aux_weights=aux_weights(self.current_epoch))
        self.writer.add_scalar("validation/loss_fixed_aux", fixed, self.current_epoch)
        return result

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
        state = dict(experiment="E-PN.1g", identity=self.identity, arch_cfg=self.ARCH, data_cfg=self.DATA,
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

    def publish(self, state):
        super().publish(state)
        if self.root.name == "SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1g_bs2":
            from report_epn1g_comparison import write_comparison
            write_comparison(self.root)

    def resume_latest(self):
        state = torch.load(self.root / "latest.path", map_location="cpu", weights_only=True, mmap=True)
        if (state["experiment"] != "E-PN.1g" or state["identity"] != self.identity or
                state["arch_cfg"] != self.ARCH or state["data_cfg"] != self.DATA or "model_train" in state):
            raise ValueError("Expected matching E-PN.1g latest checkpoint for resume")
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
