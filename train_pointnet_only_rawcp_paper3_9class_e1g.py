"""Scratch E-PN.1g on the home E-PN.1f recipe, with a separate real-data preflight."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys

from loguru import logger
import torch
import yaml

import train_pointnet_only_rawcp_paper3_9class_e1f as e1f
from trainer_C2_PNOnly_Paper9_E1g import Trainer, StopAfterCheckpoint, aux_weights

ROOT = Path(__file__).resolve().parent
RUN = Path("logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1g_bs2")
PRE = RUN.with_name(RUN.name + "_preflight")
OVERLAY = Path("config/arch/sjnet_pointnet17_rawcp_paper3_9class_e1g.yaml")
# Digest of the 23,201 original sparse cache records inventoried for the first preflight.
ORIGINAL_CACHE_MANIFEST = "882ad4fb5a4f187e0c1a6020373fa1991effe5470103426b4fde678d73a2add8"
SOURCES = [Path(__file__), OVERLAY, Path("lib/trainer/trainer_C2_PNOnly_Paper9_E1g.py"),
           Path("lib/utils/epn1g_scan_cache.py"), Path("lib/utils/partial_pointnet_regeneration.py"),
           Path("build_epn1g_cache.py"), Path("verify_epn1g_cache.py"), Path("verify_epn1g_regeneration.py"),
           Path("verify_epn1g_deterministic.py"), Path("report_epn1g_comparison.py")]


def recipe():
    arch, data = e1f.recipe()
    if arch != yaml.safe_load((e1f.RUN / "training_config.yaml").read_text()):
        raise ValueError("E-PN.1f runtime configuration differs from the base recipe")
    changes = yaml.safe_load(OVERLAY.read_text())
    if changes != dict(feature_regeneration="partial", training_feature_cache="e1g_deterministic_pnonly",
                       auxiliary_loss=dict(
            main=1.0, **aux_weights(0), linear_decay_heads=["aux2", "aux4"], start_epoch=10, end_epoch=25)):
        raise ValueError("E-PN.1g overlay differs from implemented regeneration or schedule")
    return {**arch, **changes}, data


def identity(dataset):
    prior = e1f.signature(dataset)
    # E-PN.1f was resumed with the bounded BF16 scaler. Pin to its final implementation.
    saved = json.loads((e1f.RUN / "epoch22_amp_recovery.json").read_text())["new_identity"]
    if prior != saved:
        raise ValueError("E-PN.1f reference has changed")
    sources = {str(Path(p).resolve().relative_to(ROOT)): digest for p, digest in prior["sources"].items()}
    sources.update({str(p.resolve().relative_to(ROOT)): e1f.old.sha256(p) for p in SOURCES})
    return dict(experiment="E-PN.1g", base=prior["base"], sources=sources)


def make(directory, arch, data, dataset, signature, cache, *, build_smoke_samples=False, complete=None):
    random.seed(0)
    t = Trainer(arch, data, dataset, str(directory), logger, cache=cache, build_smoke_samples=build_smoke_samples)
    t.identity = dict(signature, cache_key=cache.key, cache_complete=complete)
    prior = json.loads((e1f.RUN / "metadata.json").read_text())
    drop = {n: m.p for n, m in t.model.named_modules() if isinstance(m, torch.nn.Dropout2d)}
    expected_drop = {f"enc{i}.net.{j}.drop" for i in range(1, 5) for j in (0, 1)} | {f"up{i}.drop" for i in range(1, 5)}
    if (t.initial_hash != prior["initial_model"] or set(drop) != expected_drop or set(drop.values()) != {.3}
            or sum(p.numel() for p in t.model.parameters() if p.requires_grad) != 28869002
            or any(p.requires_grad for p in t.encoder.parameters()) or t.encoder.training
            or not t.use_ema or t.ema_decay != .99 or not isinstance(t.optimizer, torch.optim.AdamW)
            or t.early_stopping.enabled or t.expected_in_channels != 17 or t.parser.trainloader.batch_size != 2
            or {c: len(g) for c, g in t.groups.items()} != e1f.old.EXPECTED):
        raise RuntimeError("E-PN.1g model, initialization, optimizer or dataset failed the E-PN.1f contract")
    return t


def snapshot(directory, arch, data, t):
    for name, value in (("training_config", arch), ("data_cfg", data)):
        (directory / (name + ".yaml")).write_text(yaml.safe_dump(value, sort_keys=False))
    for relative, expected in t.identity["sources"].items():
        copy = directory / "source_snapshot" / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, copy)
        if e1f.old.sha256(copy) != expected:
            raise RuntimeError(f"Source changed during snapshot: {relative}")
    e1f.jsonfile(directory / "metadata.json", dict(identity=t.identity, command=[sys.executable, *sys.argv],
                 gpu=torch.cuda.get_device_name(), initial_model=t.initial_hash, pid=os.getpid(),
                 parameters=28869002, donor_counts=e1f.old.EXPECTED, scratch=True))
    e1f.csvfile(directory / "aux_schedule.csv", [dict(epoch=e, main=1., **aux_weights(e)) for e in range(100)])
    return e1f.preview(directory, arch)


def resume_signature(t):
    return [e1f.old.digest(t.model), e1f.old.digest(t.ema_model), e1f.opt_hash(t.optimizer.state_dict()),
            e1f.opt_hash(t.scheduler.state_dict()), e1f.opt_hash(t.scaler.state_dict()), t.best,
            {c: dict(counts) for c, counts in t.total_selected.items()},
            {c: dict(counts) for c, counts in t.total_success.items()}]


def smoke(directory, arch, data, dataset, signature, cache):
    t = make(directory, arch, data, dataset, signature, cache, build_smoke_samples=True)
    rates = snapshot(directory, arch, data, t)
    try:
        result = e1f.old.smoke(t)
        initial, encoder = t.initial_hash, e1f.old.digest(t.encoder)
        val = t.last_metrics["miou"]
        if (t.last_metrics["loss_fixed_aux"] != t.last_metrics["loss"] or
                t.raw_stats["regeneration"]["recomputed_cells"] <= 0 or
                any(m.training for m in t.ema_model.modules() if isinstance(m, torch.nn.Dropout2d))):
            raise ValueError("Validation reference, feature regeneration or EMA mode differs")
        t.scheduler.step()
        t.early_stopping.update(val, 0)
        t.best_val_epoch = 0
        t._save_checkpoint(0, t.train_metrics["miou"], val)
        previous, rng = resume_signature(t), e1f.samples()
    finally:
        t.writer.close()
    del t
    gc.collect()
    torch.cuda.empty_cache()
    t = make(directory, arch, data, dataset, signature, cache, build_smoke_samples=True)
    try:
        t.resume_latest()
        if (t.start_epoch != 1 or resume_signature(t) != previous or e1f.samples() != rng
                or t.optimizer.param_groups[0]["lr"] != rates[1]
                or not all((directory / f"{name}.path").is_file() for name in ("latest", "best_val", "best_small", "best_cp9"))):
            raise RuntimeError("Smoke checkpoint round-trip mismatch")
        t.train_epoch(t.parser.get_train_set(), t.model, t.optimizer, 1, e1f.old.iouEval(20, t.device, [0]), None, limit=1)
        if any(int(v["step"]) != 7 for v in t.optimizer.state.values()) or e1f.old.digest(t.encoder) != encoder:
            raise RuntimeError("Smoke did not resume optimizer or freeze encoder")
        e1f.jsonfile(directory / "smoke.json", dict(passed=True, initial_model=initial, identity=signature,
                     cache_key=cache.key, cache_directory=str(cache.root), cache_records=len(list(cache.root.glob("*/*.npz"))),
                     resumed_epoch=1, resumed_optimizer_steps=7, rng_restored=True, **result))
    finally:
        t.writer.close()


def check_production_report(parity, cache, complete, parity_identity):
    if (not all(parity.get(k) is True for k in ("passed", "parity_passed", "speed_passed"))
            or parity.get("cache_scope") != "complete production"
            or parity.get("identity") != parity_identity
            or parity.get("cache_key") != cache.key or parity.get("cache_root") != str(cache.root)
            or parity.get("complete") != complete or parity.get("manifest_sha256") != complete["manifest_sha256"]):
        raise ValueError("Exact equivalence and speed must pass with the verified production cache")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--action", required=True, choices=("smoke", "train", "resume"))
    cli.add_argument("--dataset", default="SemanticKitti")
    cli.add_argument("--preflight", type=Path, default=PRE)
    cli.add_argument("--cache-parent", type=Path,
                     help="Read-only, completed dedicated E-PN.1g training cache (train/resume only).")
    args = cli.parse_args()
    if args.action == "train" and RUN.exists():
        cli.error(f"Scratch run directory already exists: {RUN}")
    if args.action == "resume" and not (RUN / "latest.path").is_file():
        cli.error(f"Resume requires a committed latest.path in {RUN}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    arch, data = recipe()
    signature = identity(args.dataset)
    e1f.old.verify_gate(args.dataset)
    for row in json.loads((e1f.old.DB / "manifest.json").read_text()):
        if e1f.old.sha256(e1f.old.DB / row["file"]) != row["sha256"]:
            raise ValueError("Donor hash mismatch: " + row["donor_id"])
    from lib.utils.epn1g_scan_cache import ScanCache
    checks = args.preflight / "lab_deterministic"
    smoke_dir = checks / "smoke"
    if args.action == "smoke":
        if args.cache_parent is not None:
            cli.error("Smoke builds only sample-local bases in its own directory")
        smoke_dir.mkdir(exist_ok=False, parents=True)
        logger.add(smoke_dir / "log.txt")
        cache = ScanCache(smoke_dir / "sample_cache", Path(args.dataset), data["learning_map"],
                          torch.device("cuda"), create=True)
        smoke(smoke_dir, arch, data, args.dataset, signature, cache)
        return
    from verify_epn1g_deterministic import validation_identity
    from verify_epn1g_cache import MANIFEST, inventory, sha256
    parity = json.loads((checks / "equivalence.json").read_text())
    report = json.loads((smoke_dir / "smoke.json").read_text())
    if report.get("passed") is not True or report.get("identity") != signature:
        raise ValueError("Missing matching E-PN.1g training smoke")
    if sha256(args.preflight / MANIFEST) != ORIGINAL_CACHE_MANIFEST:
        raise ValueError("Reference digest for original train/validation caches changed")
    inventory(Path(args.dataset), args.preflight)
    cache_parent = args.cache_parent or Path(parity["cache_root"]).parent
    cache = ScanCache(cache_parent, Path(args.dataset), data["learning_map"],
                      torch.device("cuda"), create=False)
    if cache.key != report["cache_key"]:
        raise ValueError("Dedicated training cache differs from the smoke GPU/encoder/projection")
    complete = cache.require_complete()
    check_production_report(parity, cache, complete, validation_identity(args.dataset))
    if args.action == "train":
        RUN.mkdir(parents=True, exist_ok=False)
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logger.add(RUN / "log.txt")
        t = make(RUN, arch, data, args.dataset, signature, cache, complete=complete)
        try:
            if t.initial_hash != report["initial_model"]:
                raise ValueError("Scratch initialization differs from smoke")
            if args.action == "resume":
                t.resume_latest()
            else:
                snapshot(RUN, arch, data, t)
                shutil.copyfile(checks / "equivalence.json", RUN / "equivalence.json")
                shutil.copyfile(smoke_dir / "smoke.json", RUN / "smoke.json")
            logger.info("E-PN.1g {} PID={} start_epoch={} init={}", args.action, os.getpid(), t.start_epoch, t.initial_hash)
            t.train()
            e1f.jsonfile(RUN / "status.json", dict(status="completed", epoch=t.history[-1]["epoch"]))
        except StopAfterCheckpoint as request:
            e1f.jsonfile(RUN / "status.json", dict(status="stopped_after_checkpoint", epoch=request.args[0]))
        finally:
            t.writer.close()


if __name__ == "__main__":
    main()
