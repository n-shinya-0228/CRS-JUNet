"""Bounded checks through the real PointNet-only training and validation loops."""

import copy
import gzip
import json
import math
import os
from itertools import islice

import torch

from lib.utils.ioueval import iouEval


class LimitedBatches:
    def __init__(self, loader, count, report):
        self.loader = loader
        self.count = min(count, len(loader))
        self.report = report
        if not self.count:
            raise RuntimeError("Smoke test requires a nonempty data loader")

    def __len__(self):
        return self.count

    def __iter__(self):
        for batch in islice(self.loader, self.count):
            features, mask, labels = batch[:3]
            b, c, h, w = features.shape
            assert c == 16 and mask.shape == (b, 1, h, w)
            assert labels.shape == (b, h, w)
            assert batch[8].shape == labels.shape
            assert torch.isfinite(features).all()
            assert batch[14].sum().item() == 0.0
            self.report.update(
                dataset_batch_shape=list(features.shape),
                mask_batch_shape=list(mask.shape), paste_mask_sum=0.0,
            )
            yield batch


def check_sample(dataset):
    dataset = copy.copy(dataset)
    dataset.is_train = False
    if not len(dataset):
        raise RuntimeError("No training samples found")
    sample = dataset[0]
    bev_file = dataset.scan_files[0]
    cache_file = dataset.get_pointnet_file(bev_file)
    with gzip.open(cache_file, "rb") as stream:
        sparse = torch.load(stream, map_location="cpu", weights_only=True)
    with gzip.open(bev_file, "rb") as stream:
        polar = torch.load(stream, map_location="cpu", weights_only=True)
    dense, occupied = dataset.load_pointnet_feature(bev_file)
    features, mask, labels = sample[:3]
    mismatch = torch.count_nonzero(occupied != (mask.squeeze(0) > 0)).item()
    assert len(sample) == 16
    assert features.shape == (16, dataset.height, dataset.width)
    assert mask.shape == (1, dataset.height, dataset.width)
    assert labels.shape == (dataset.height, dataset.width)
    assert torch.equal(features, dense * (mask > 0))
    assert torch.equal(mask, polar["mask_t"].float())
    assert torch.equal(labels, polar["labels_t"].long())
    assert mismatch == 0, f"Occupancy mismatched cells: {mismatch}"
    assert torch.isfinite(features).all()
    assert sample[14].sum().item() == 0.0
    return dict(
        cache_path=cache_file, polar_path=bev_file,
        sparse_shape=list(sparse["features"].shape),
        dense_shape=list(dense.shape), dataset_shape=list(features.shape),
        mask_shape=list(mask.shape), labels_shape=list(labels.shape),
        has_nan=bool(torch.isnan(features).any()),
        has_inf=bool(torch.isinf(features).any()),
        occupancy_mismatched_cells=mismatch,
        occupancy_cells=int(occupied.sum()),
        copy_paste_prob=dataset.copy_paste_prob,
        paste_mask_sum=sample[14].sum().item(),
    )


def run_smoke_test(trainer, batches, train_only=False):
    if not 1 <= batches <= 10:
        raise ValueError("Smoke test must use 1-10 training batches")
    if trainer.pretrained or trainer.resume or trainer.start_epoch != 0:
        raise ValueError("Smoke test must use random initialization")
    if not trainer.gpu or trainer.multi_gpu:
        raise RuntimeError("This memory smoke test requires a single CUDA GPU")

    report = dict(
        status="running", batch_size=trainer.ARCH["train"]["batch_size"],
        train_batches_per_epoch=trainer.parser.get_train_size(),
        train_samples=len(trainer.parser.train_dataset),
        valid_samples=len(trainer.parser.valid_dataset),
        model_in_channels=trainer.expected_in_channels,
        copy_paste="OFF", from_scratch=True, full_training_started=False,
        optimizer_steps=0, train_losses=[], valid_losses=[],
        debug_eval_losses=[], validation_performed=False,
        train_only_smoke=train_only,
        train_precision="bfloat16 autocast", valid_precision="float32",
    )
    report_path = os.path.join(trainer.log, "smoke_report.json")
    total_memory = torch.cuda.get_device_properties(trainer.device).total_memory
    report["gpu"] = torch.cuda.get_device_name(trainer.device)
    report["gpu_total_bytes"] = total_memory
    phase = "dataset"
    handles = []
    original_mix_losses = trainer._mix_losses

    def record_memory():
        allocated = torch.cuda.max_memory_allocated(trainer.device)
        reserved = torch.cuda.max_memory_reserved(trainer.device)
        report["peak_allocated_bytes"] = allocated
        report["peak_reserved_bytes"] = reserved
        trainer.logger.info(
            f"Smoke {phase}: peak allocated {allocated / 2**30:.3f} GiB, "
            f"peak reserved {reserved / 2**30:.3f} GiB"
        )
        return allocated, reserved

    def check_memory_margin():
        _, reserved = record_memory()
        # Leave at least 512 MiB for the display and other CUDA allocations.
        if reserved > total_memory - 512 * 2**20:
            raise MemoryError("Less than 512 MiB headroom at peak reserved memory")

    def before_forward(model, args):
        shape = list(args[0].shape)
        assert shape[1] == 17
        report["model_input_shape"] = shape
        trainer.logger.info(f"Smoke {phase}: forward input {shape}")

    def after_forward(model, args, outputs):
        b, _, h, w = args[0].shape
        shapes = {}
        for key in ("logits", "aux2", "aux4", "aux8", "boundary"):
            out = outputs[key]
            channels = 1 if key == "boundary" else trainer.parser.get_n_classes()
            assert out.shape == (b, channels, h, w), (key, out.shape)
            assert torch.isfinite(out).all(), f"Nonfinite {key}"
            shapes[key] = list(out.shape)
        report[f"{phase}_output_shapes"] = shapes
        report[f"{phase}_outputs_finite"] = True
        trainer.logger.info(f"Smoke {phase}: all output shapes and finite checks passed")
        check_memory_margin()

    def checked_losses(*args, **kwargs):
        loss = original_mix_losses(*args, **kwargs)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite {phase} loss: {value}")
        report[f"{phase}_losses"].append(value)
        trainer.logger.info(f"Smoke {phase}: loss {value:.6f}")
        return loss

    def after_step(optimizer, args, kwargs):
        grads = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        assert grads and torch.stack([torch.isfinite(g).all() for g in grads]).all()
        assert torch.stack([
            torch.isfinite(p).all() for p in trainer.model.parameters()
        ]).all()
        report["optimizer_steps"] += 1
        report["backward_finite"] = True
        trainer.logger.info(f"Smoke optimizer step {report['optimizer_steps']} completed")
        check_memory_margin()

    torch.cuda.reset_peak_memory_stats(trainer.device)
    try:
        report["sample"] = check_sample(trainer.parser.train_dataset)
        trainer.logger.info(f"Dataset sanity: {report['sample']}")
        assert trainer.expected_in_channels == 17
        assert all(d.copy_paste_prob == 0.0 for d in (
            trainer.parser.train_dataset, trainer.parser.valid_dataset,
        ))
        train_loader = LimitedBatches(trainer.parser.get_train_set(), batches, report)
        if train_only:
            from torch.utils.data import DataLoader
            from lib.dataset.Parser_PointNetOnly import bev_collate_fn
            eval_dataset = copy.copy(trainer.parser.train_dataset)
            eval_dataset.is_train = False
            # Debug frames are not a replacement for the configured validation split.
            debug_loader = DataLoader(
                eval_dataset, batch_size=trainer.ARCH['train']['batch_size'],
                shuffle=False, num_workers=0, pin_memory=True, collate_fn=bev_collate_fn,
            )
            val_loader = LimitedBatches(debug_loader, 1, report)
        else:
            val_loader = LimitedBatches(trainer.parser.get_valid_set(), 1, report)
        evaluator = iouEval(trainer.parser.get_n_classes(), trainer.device,
                            [i for i, w in enumerate(trainer.loss_w) if w < 1e-10])
        models = [trainer.model]
        if trainer.ema_model is not None:
            models.append(trainer.ema_model)
        for model in models:
            handles.append(model.register_forward_pre_hook(before_forward))
            handles.append(model.register_forward_hook(after_forward))
        handles.append(trainer.optimizer.register_step_post_hook(after_step))
        trainer._mix_losses = checked_losses
        initial_weight = trainer.model.final_logits.weight.detach().cpu().clone()

        phase = "train"
        trainer.train_epoch(train_loader, trainer.model, trainer.optimizer, 0,
                            evaluator, None, report=1)
        assert report["optimizer_steps"] == len(train_loader), "Optimizer step skipped"
        assert not torch.equal(initial_weight, trainer.model.final_logits.weight.detach().cpu())
        report["weights_updated"] = True
        report["train_peak_allocated_bytes"], report["train_peak_reserved_bytes"] = record_memory()

        phase = "debug_eval" if train_only else "valid"
        if train_only:
            trainer.logger.warning("DEBUG EVAL ON TRAINING FRAMES: the following metrics are not validation performance")
        trainer.validate(val_loader, trainer.model, evaluator,
                         trainer.parser.get_xentropy_class_string)
        report['validation_performed'] = not train_only
        torch.cuda.synchronize(trainer.device)
        check_memory_margin()
        report["status"] = "passed"
        trainer.logger.info("Smoke test passed; no full training or checkpoint save was performed")
    except Exception as exc:
        report.update(status="failed", failed_phase=phase, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record_memory()
        trainer._mix_losses = original_mix_losses
        for handle in handles:
            handle.remove()
        with open(report_path, "w") as stream:
            json.dump(report, stream, indent=2)
        trainer.logger.info(f"Smoke report: {report_path}")
    return report
