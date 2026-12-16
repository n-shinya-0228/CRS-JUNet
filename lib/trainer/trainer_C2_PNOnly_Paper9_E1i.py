"""E-PN.1i training changes only. Keep the E-PN.1h validation and epoch loop."""
from collections import Counter
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean
import time

import torch

from trainer_C2_PNOnly_Paper9 import NineCounts, CLASSES
from trainer_C2_PNOnly_Paper9_E1f import atomic, restore_rng, rng_state, jsonfile
from trainer_C2_PNOnly_Paper9_E1h import Trainer as Previous, StopAfterCheckpoint, aux_weights
from lib.utils.raw_point_copy_paste_e0c import stable_seed

BASE = Path("logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1h_bs2")


class ComparisonPaused(Exception):
    pass


def comparison(history):
    def summarize(rows):
        metrics = ("miou", "small_miou", "cp9_miou")
        best = {k: max(rows, key=lambda r: r["valid"][k]) for k in metrics}
        return {k: dict(epoch=r["epoch"], value=r["valid"][k]) for k,r in best.items()}

    def window(rows):
        rows = rows[:21]
        assert [r["epoch"] for r in rows] == list(range(21))
        curve = [dict(epoch=r["epoch"], main=r["valid"]["loss_main"], fixed=r["valid"]["loss_fixed_aux"],
                      train=r["train"]["loss"], objects=r["cp"]["objects"], seconds=r["epoch_seconds"],
                      skip=r["cp"]["skipped_optimizer_steps"], coverage_pct=r["coverage"]["all"]["cum_coverage_pct"],
                      erase_fraction=r["cp"].get("cell_dropout", {}).get("all_scan_fraction"),
                      retained_labels=r["cp"]["nonzero_labels_on_dropped_cells"]) for r in rows]
        return dict(best=summarize(rows), epoch20=rows[-1]["valid"], curve=curve,
                    mean16_20={k:mean(r["valid"][k] for r in rows[16:]) for k in ("miou","small_miou","cp9_miou")},
                    totals={k:sum(r[k] for r in curve) for k in ("objects","seconds","skip","retained_labels")})
    baseline = json.loads((BASE/"training_history.json").read_text())
    return dict(E1h=window(baseline), E1i=window(history), E1h_best_31=summarize(baseline),
                E1h_erase_note="Actual grid erase rate unlogged (null). Expected 0.05 across scans.")


def augment(tensors, seed, config, stats):
    # Preserve the four scan-level draws in pnonly_rawcp.augment, then use the same grid draw.
    gen = torch.Generator().manual_seed(seed)
    torch.rand(1, generator=gen)
    shift = int(torch.randint(0, 512, (1,), generator=gen))
    values = [v.roll(shift, -1) for v in tensors]
    if torch.rand(1, generator=gen) > .5:
        values = [v.flip([-1]) for v in values]
    point, mask, label, height, paste = values
    stats["scans"] += 1
    if torch.rand(1, generator=gen) <= 1 - config["probability"]:
        return tuple(values), 0
    keep = torch.rand((512,512), generator=gen) > config["erase_rate"]
    erased = ~keep
    stats["applied"] += 1
    stats["eligible"] += keep.numel()
    stats["erased"] += int(erased.sum())
    stats["erased_observed"] += int((erased & mask[0].bool()).sum())
    stats["paste_overlap"] += int((erased & paste[0].bool()).sum())
    lost = int((erased & mask[0].bool() & (label != 0)).sum())
    stats["retained_nonzero_labels"] += lost
    return (point*keep, mask*keep, label, height*keep, paste*keep), lost


def dropout_summary(stats):
    return dict(stats, applied_fraction=stats["applied"]/stats["scans"],
                applied_erase_fraction=stats["erased"]/stats["eligible"] if stats["eligible"] else None,
                all_scan_fraction=stats["erased"]/(stats["scans"]*512*512))


class Trainer(Previous):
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
            values, dropped = augment(values, sample["augmentation_seed"],
                                      self.ARCH["input_cell_dropout"], self.dropout_counts)
            counts.add(sample, values[-1], dropped)
            inputs.append(values)
        return [torch.stack(parts).to(self.device) for parts in zip(*inputs)]

    def train_epoch(self, train_loader, model, optimizer, epoch, evaluator, color_fn, report=3000, *, limit=None):
        if self.build_smoke_samples and limit is None:
            raise ValueError("Smoke cache generation requires a bounded batch count")
        self.current_epoch = self.raw.epoch = epoch
        weights = aux_weights(epoch)
        self.w_aux2, self.w_aux4, self.w_aux8 = (weights[k] for k in ("aux2", "aux4", "aux8"))
        self.logger.info("E-PN.1i epoch {} auxiliary weights {}", epoch, weights)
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
        self.dropout_counts = Counter(applied=0, eligible=0, erased=0, erased_observed=0,
                                      paste_overlap=0, retained_nonzero_labels=0)
        norms = []
        skipped = 0
        scale_start = self.scaler.get_scale()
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
                jsonfile(self.root/"nonfinite_loss.json", dict(epoch=epoch, batch=i, count=1))
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}, batch {i}")
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            norms.append(total_norm.detach())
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
        norm_values = torch.stack(norms).cpu()
        finite = norm_values[torch.isfinite(norm_values)]
        self.raw_stats = dict(epoch=epoch, amp_dtype="bfloat16", amp_scale_start=scale_start,
                nonfinite_loss_count=0, nonfinite_gradient_norm_count=batches-len(finite),
                gradient_norm_mean=finite.mean().item() if len(finite) else None,
                gradient_norm_max=finite.max().item() if len(finite) else None,
                cell_dropout=dropout_summary(self.dropout_counts),
                attempt_rate=counts.t["attempted_scans"]/counts.t["scans"],
                cumulative_objects=self.cover["all"]["cum_success"],
                weight_decay=[group["weight_decay"] for group in optimizer.param_groups],
                skipped_optimizer_steps=skipped,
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
        state = dict(experiment="E-PN.1i", identity=self.identity, arch_cfg=self.ARCH, data_cfg=self.DATA,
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
        if epoch == self.ARCH["comparison_pause_epoch"]:
            self.pause_comparison()
        marker = self.root / "STOP_AFTER_CHECKPOINT"
        if marker.exists():
            marker.rename(self.root / f"stop_request_epoch_{epoch:02d}")
            raise StopAfterCheckpoint(epoch)

    def resume_latest(self):
        state = torch.load(self.root / "latest.path", map_location="cpu", weights_only=True, mmap=True)
        if (state["experiment"] != "E-PN.1i" or state["identity"] != self.identity or
                state["arch_cfg"] != self.ARCH or state["data_cfg"] != self.DATA or "model_train" in state):
            raise ValueError("Expected matching E-PN.1i latest checkpoint for resume")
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


    def pause_comparison(self):
        for name in ("latest", "best_val", "best_small", "best_cp9"):
            if not (self.root / (name + ".path")).is_file():
                raise RuntimeError(f"Missing checkpoint {name}")
        jsonfile(self.root/"comparison_21.json", comparison(self.history))
        jsonfile(self.root/"status.json", dict(status="comparison_paused", epoch=20,
                 completed_epochs=21, next_epoch=21))
        raise ComparisonPaused
