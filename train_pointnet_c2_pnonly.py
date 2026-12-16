"""C.2-PNOnly training, checkpoint resume, or bounded real-data preflight."""
import argparse
import json
import math
from itertools import islice
from pathlib import Path
import sys

import torch
import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib/trainer"))
from trainer_C2_PointNetOnly import Trainer
from lib.utils.ioueval import iouEval

FORMAL = Path("logs/SJNet3_C2_PointNetOnly_CP0")
REFERENCE = Path("logs/SJNet3_PointNet_stepC2_local3_gated_lr2e3_bs3")
HISTORICAL_CONFIGS = ROOT / "config/references/c2_396385a5"
ARCH = ROOT / "config/arch/sjnet_c2_pointnetonly.yaml"
LABELS = ROOT / "config/labels/semantic-kitti.yaml"


def verify_run_recipe(arch, data, ref=None):
    if ref is None and REFERENCE.exists():
        ref = REFERENCE
    if ref is None:
        source = "C.2 Git commit 396385a5051d3358b9d4c471268ca8be4e09ff3d"
        arch_path = HISTORICAL_CONFIGS / "sjnet_pointnet_gated_local3_stablelr.yaml"
        labels_path = HISTORICAL_CONFIGS / "semantic-kitti.yaml"
    else:
        source = f"C.2 run snapshots in {ref.resolve()}"
        arch_path = ref / "arch_cfg.yaml"
        labels_path = ref / "data_cfg.yaml"
    saved = yaml.safe_load(arch_path.read_text())
    labels = yaml.safe_load(labels_path.read_text())
    expected_model = dict(saved["model"], name="SJNet3_C2_PointNetOnly", in_channels=17)
    if (saved["model"]["name"] != "SJNet3_PointNet_Gated_Local3" or
            saved["model"]["in_channels"] != 24 or expected_model != arch["model"] or
            any(saved[key] != arch[key] for key in ("train", "dataset", "post")) or labels != data):
        raise ValueError(f"C.2 recipe or label mapping differs from {source}")
    return source


def smoke(t, count):
    model = t.model
    if not t.gpu or t.multi_gpu:
        raise ValueError("GPU smoke requires one CUDA device")
    bs = t.parser.batch_size
    report = dict(batch_size=bs, context_mask=t.context_mask, steps=[], losses=[], paste_sums=[],
                  train_scans=len(t.parser.train_dataset), validation_scans=len(t.parser.valid_dataset),
                  parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name())
    if report["validation_scans"] != 4071 or t.parser.valid_sequences != [8]:
        raise ValueError("Expected 4071 sequence 08 frames")
    from smoke_PointNetOnly import check_sample
    report["cache"] = [check_sample(ds) for ds in (t.parser.train_dataset, t.parser.valid_dataset)]
    handles = []
    def check_heads(module, args, outputs):
        assert list(args[0].shape) == [bs,17,512,512]
        for key, channels in (("logits",20),("aux2",20),("aux4",20),("aux8",20),("boundary",1)):
            assert outputs[key].shape == (bs,channels,512,512) and outputs[key].isfinite().all()
    def remember_mask(module, args):
        nonlocal mask
        mask = args[0][:, 16:17].detach()
    def inspect_context(module, args):
        refined = args[0].detach()
        assert refined.shape == (bs, 16, 512, 512)
        outside = (refined * (1 - mask)).abs().max().item()
        report.setdefault("context_outside_abs_max", []).append(outside)
        assert math.isfinite(outside)
    mask = None
    def check_step(opt, args, kwargs):
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        norms = {name: p.grad.norm().item() for name, p in (
            ("local3", model.point_context.local[0].conv.weight),
            ("encoder", next(model.enc1.parameters())), ("head",model.final_logits.weight))}
        assert all(math.isfinite(n) and n > 0 for n in norms.values())
        report["steps"].append(norms)
    def batches():
        for sample in islice(t.parser.trainloader, count):
            report["paste_sums"].append(sample[14].sum().item())
            assert report["paste_sums"][-1] == 0
            yield sample
    class Limited:
        def __iter__(self):
            return batches()
        def __len__(self):
            return count
    original = t._mix_losses
    def checked_loss(*args, **kwargs):
        value = original(*args, **kwargs)
        report["losses"].append(value.detach().item())
        assert math.isfinite(report["losses"][-1])
        return value
    t._mix_losses = checked_loss
    torch.cuda.reset_peak_memory_stats()
    try:
        handles.append(model.register_forward_pre_hook(remember_mask))
        handles.append(model.stem_feat.register_forward_pre_hook(inspect_context))
        handles.append(model.register_forward_hook(check_heads))
        handles.append(t.optimizer.register_step_post_hook(check_step))
        t.train_epoch(Limited(), model, t.optimizer, 0, iouEval(20,t.device,[0]), None, report=1)
        assert len(report["steps"]) == len(report["losses"]) == count
        report.update(train_peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                      train_peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        t._mix_losses = original
        t.validate(islice(t.parser.get_valid_set(), 1), model, iouEval(20,t.device,[0]),
                   t.parser.get_xentropy_class_string)
        report["validation_one_batch"] = t.last_metrics
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        for hook in handles:
            hook.remove()
        t._mix_losses = original
        report.update(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        (Path(t.log)/"smoke.json").write_text(json.dumps(report, indent=2))
        logger.info("Smoke report {}", Path(t.log)/"smoke.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", required=True)
    p.add_argument("--log", required=True, type=Path)
    p.add_argument("--batch-size", type=int, choices=(2, 3),
                   help="Override only the batch size after checking the base recipe.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke-batches", type=int, choices=range(3,11))
    mode.add_argument("--resume", action="store_true",
                      help="Continue from latest.path in this log directory.")
    p.add_argument("--reference-run", type=Path,
                   help="Verify against this run's snapshots. By default use the local C.2 run "
                        "when present, otherwise the bundled configs from commit 396385a5.")
    args = p.parse_args()
    arch, data = (yaml.safe_load(path.read_text()) for path in (ARCH, LABELS))
    if args.smoke_batches:
        if args.log.resolve() == FORMAL.resolve():
            p.error("Choose a separate smoke log")
    else:
        try:
            source = verify_run_recipe(arch, data, args.reference_run)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            p.error(f"C.2 run recipe verification required: {exc}")
    base_batch = arch["train"]["batch_size"]
    if args.batch_size is not None and args.batch_size != base_batch:
        if args.log.resolve() == FORMAL.resolve():
            p.error("Choose a separate log for a batch-size variant")
        arch["train"]["batch_size"] = args.batch_size
    if args.resume:
        if not (args.log/"latest.path").is_file():
            p.error("No latest.path in the requested log directory")
        for filename, cfg in (("arch_cfg.yaml", arch), ("data_cfg.yaml", data)):
            if yaml.safe_load((args.log/filename).read_text()) != cfg:
                p.error(f"Resume settings do not match {args.log/filename}")
    else:
        args.log.mkdir(parents=True, exist_ok=False)
        (args.log/"arch_cfg.yaml").write_text(yaml.safe_dump(arch, sort_keys=False))
        (args.log/"data_cfg.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        (args.log/"command.json").write_text(json.dumps(sys.argv))
    logger.add(args.log/"log.txt")
    if not args.smoke_batches:
        logger.info("Verified base training recipe and label mapping against {}", source)
    if arch["train"]["batch_size"] != base_batch and not args.resume:
        logger.info("Batch-size variant: {} -> {}; training from scratch", base_batch, args.batch_size)
    trainer = Trainer(arch, data, args.dataset, str(args.log), logger)
    try:
        if args.smoke_batches:
            smoke(trainer, args.smoke_batches)
        else:
            if args.resume:
                trainer.resume_latest()
            trainer.train()
    finally:
        trainer.writer.close()

if __name__ == "__main__":
    main()
