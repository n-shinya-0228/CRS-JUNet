"""Scratch E-PN.1h, isolated preflight and epoch-boundary resume."""
import argparse
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import yaml
from loguru import logger

import train_pointnet_only_rawcp_paper3_9class_e1g as g
from trainer_C2_PNOnly_Paper9_E1h import Trainer, StopAfterCheckpoint, aux_weights, predictions, metrics
from trainer_C2_PNOnly_Paper9_E1f import jsonfile, csvfile
from trainer_C2_PointNetOnly import scheduler_preview, EarlyStopping
from lib.utils.epn1g_scan_cache import ScanCache, regenerate_cached
from verify_epn1g_deterministic import validation_identity, compare_tensors, model_parity

old = g.e1f.old
ROOT = g.ROOT
RUN = g.RUN.with_name(g.RUN.name.replace("E1g", "E1h"))
PRE = RUN.with_name(RUN.name + "_preflight")
CACHE = g.PRE / "lab_deterministic/train_cache"
KEY = "f39c348c5016861d3aaa9287d0cb7125d192cde73e044bf39f04ca5ff80c6256"
INITIAL = "0002b1b36cd1bbe3a4fc4e1858525bc39db804adc5d1548f82f81712b75f30a7"
OVERLAY = Path("config/arch/sjnet_pointnet17_rawcp_paper3_9class_e1h.yaml")
OWN = [Path(__file__).resolve().relative_to(ROOT), OVERLAY, Path("lib/trainer/trainer_C2_PNOnly_Paper9_E1h.py")]


def read(path):
    return json.loads(path.read_text())


def recipe():
    arch, data = old.recipe(24)
    assert arch == yaml.safe_load((old.RUN / "arch_cfg.yaml").read_text())
    assert data == yaml.safe_load((old.RUN / "data_cfg.yaml").read_text())
    assert data["split"] == dict(train=[*range(8),9,10], valid=[8], test=[8])
    data["split"]["test"] = list(range(11,22))
    overlay = yaml.safe_load(OVERLAY.read_text())
    assert overlay == dict(feature_regeneration="partial", training_feature_cache="e1g_deterministic_pnonly",
        evaluation_primary_mode="height_off", auxiliary_loss=dict(main=1., **aux_weights(0),
        linear_decay_heads=["aux2","aux4"], start_epoch=50, end_epoch=60))
    base, _ = g.recipe()
    assert all(base[k] == v for k,v in arch.items() if k != "train")
    return {**arch, **overlay}, data


def check_inputs(dataset, smoke):
    signature = g.identity(dataset)
    assert signature == read(g.RUN / "smoke.json")["identity"]
    signature["experiment"] = "E-PN.1h"
    signature["sources"].update({str(p): old.sha256(p) for p in OWN})
    old.verify_gate(dataset)
    for donor in read(old.DB / "manifest.json"):
        if old.sha256(old.DB / donor["file"]) != donor["sha256"]:
            raise ValueError("Donor hash mismatch " + donor["donor_id"])
    if smoke and not (PRE / "pointnet_cache.sha256").exists():
        from verify_epn1g_cache import inventory
        inventory(Path(dataset), PRE)
    assert old.sha256(PRE / "pointnet_cache.sha256") == g.ORIGINAL_CACHE_MANIFEST
    assert old.sha256(g.PRE / "pointnet_cache.sha256") == g.ORIGINAL_CACHE_MANIFEST
    _, data = recipe()
    cache = ScanCache(CACHE, Path(dataset), data["learning_map"], "cuda", create=False)
    assert cache.key == KEY and not cache.writable
    parity = read(g.RUN / "equivalence.json")
    verified = PRE / "cache_compatibility.json"
    if not verified.is_file() or any(p.stat().st_ctime_ns >= verified.stat().st_mtime_ns
                                     for p in cache.root.glob("*/*.npz")):
        complete = cache.require_complete()
    else:
        complete = read(cache.root / "complete.json")
        assert old.sha256(cache.root / "manifest.json") == complete["manifest_sha256"]
        assert read(verified)["complete"] == complete
        assert sorted(json.loads((cache.root/"manifest.json").read_text())) == cache._train_scans()
        assert all(cache.path(scan).is_file() for scan in cache._train_scans())
    g.check_production_report(parity, cache, complete, validation_identity(dataset))
    assert len(parity["samples"]) == 31 and all(row["passed"] for row in parity["samples"])
    signature.update(cache_key=KEY, cache_complete=complete)
    if smoke:
        jsonfile(PRE / "cache_compatibility.json", dict(passed=True, complete=complete, cache=str(cache.root),
            source_spec=cache.spec, verified_sha256_records=19130, original_manifest=g.ORIGINAL_CACHE_MANIFEST,
            original_records=23201, parity_source=str(g.RUN/"equivalence.json"), writable=cache.writable))
    return signature, cache


def make(directory, arch, data, dataset, signature, cache):
    random.seed(0)
    t = Trainer(arch, data, dataset, str(directory), logger, cache=cache)
    t.identity = signature
    assert t.initial_hash == INITIAL == old.digest(t.ema_model) == read(old.RUN/"metadata.json")["initial_model"]
    assert read(g.RUN/"metadata.json")["initial_model"] == INITIAL
    assert not t.encoder.training and not any(p.requires_grad for p in t.encoder.parameters())
    assert old.digest(t.encoder) == read(g.RUN / "smoke.json")["encoder_state"]
    assert t.use_ema and t.ema_decay == .99 and t.expected_in_channels == 17
    assert sum(p.numel() for p in t.model.parameters() if p.requires_grad) == 28869002
    assert [m.p for m in t.model.modules() if isinstance(m, torch.nn.Dropout2d)] == [.3]*12
    assert (t.w_lovasz, t.w_boundary, t.w_paste, t.criterion_main.gamma) == (.5, .2, 0., 1.)
    assert {c:len(group) for c,group in t.groups.items()} == old.EXPECTED
    assert sum(old.EXPECTED.values()) == 15215 and list(old.CLASSES) == [2,3,4,5,6,7,8,18,19]
    assert (len(t.raw),len(t.parser.trainloader),len(t.parser.valid_dataset)) == (19130,9565,4071)
    assert (t.parser.batch_size,t.parser.workers,t.parser.validloader.drop_last) == (2,4,False)
    assert t.parser.test_sequences == list(range(11,22)) and t.parser.valid_sequences == [8]
    assert isinstance(t.optimizer, torch.optim.AdamW) and len(t.optimizer.param_groups)==1
    group = t.optimizer.param_groups[0]
    assert (group["lr"],group["weight_decay"],group["betas"],group["eps"]) == (.0002,.005,(.9,.999),1e-8)
    assert t.early_stopping.enabled and not t.optimizer.state and not t.history
    return t


def snapshot(directory, t):
    for name, value in (("training_config",t.ARCH), ("data_cfg",t.DATA)):
        (directory / (name+".yaml")).write_text(yaml.safe_dump(value,sort_keys=False))
    for name, expected in t.identity["sources"].items():
        copy = directory / "source_snapshot" / name
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT / name, copy)
        assert old.sha256(copy) == expected
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    jsonfile(directory/"metadata.json",dict(identity=t.identity,command=[sys.executable,*sys.argv],
        gpu=torch.cuda.get_device_name(), initial_model=t.initial_hash, encoder_state=old.digest(t.encoder),
        pid=os.getpid(), parameters=28869002, donor_counts=old.EXPECTED, scratch=True, git=commit,
        primary=t.primary, cache_root=str(t.cache.root)))
    lr = scheduler_preview(t.ARCH["train"],70)
    saved = re.findall(r"Epoch (\d+) \| Learning rate: ([\d.e+-]+)",(old.RUN/"log.txt").read_text())
    assert len(saved) == 31 and all(f"{lr[int(i)]:.6e}" == value for i,value in saved)
    assert math.isclose(lr[5],.002) and math.isclose(lr[-1],.00001)
    csvfile(directory/"lr_schedule.csv",[dict(epoch=i,train_lr=lr[i],after_scheduler_step=lr[i+1]) for i in range(70)])
    csvfile(directory/"aux_schedule.csv",[dict(epoch=i,main=1.,**aux_weights(i)) for i in range(70)])
    return lr


def synthetic(t):
    from evaluate_c2_pnonly_classalpha import final_pred
    raw = torch.tensor([[[7,7,7,8,8,8,0,8]]])
    gt = torch.tensor([[[7,2,0,8,3,0,8,8]]])
    height = torch.full(raw.shape,-.4)
    height[..., -1] = 0.
    logits = torch.zeros(1,20,1,8).scatter_(1,raw[:,None],1.)
    off,on = predictions(logits,height)
    assert torch.equal(off,raw) and torch.equal(on,final_pred(logits,height))
    results = []
    for pred in (off,on):
        ev = old.iouEval(20,"cpu",[0])
        ev.addBatch(pred,gt)
        results.append(metrics(ev,str))
    # Use the exact denominator from iouEval.getIoU, including its epsilon.
    for group, expected in zip(results, ({"7":(1,1,0),"8":(2,1,0)}, {"7":(0,0,1),"8":(1,0,1)})):
        for key, (tp,fp,fn) in expected.items():
            item = group["riders"][key]
            assert (item["tp"], item["fp"], item["fn"]) == (tp,fp,fn)
            assert item["iou"] == tp / (tp + fp + fn + 1e-15)
    stop = EarlyStopping(**t.ARCH["train"]["early_stopping"])
    for epoch in range(31):
        assert stop.update(.5 if epoch == 0 else .5005,epoch) == (epoch==30)
    assert stop.bad_epochs == 30 and stop.best_score == .5
    assert not stop.update(.501,31) and stop.bad_epochs == 0


def regression(t):
    # Use the same real training base for the original and a successful native paste.
    mapping = t.DATA["learning_map"]
    for i in range(64):
        sample = t.raw[i]
        t.prepare(sample)
        if sample["placement"]:
            break
    else:
        raise RuntimeError("No successful CP case")
    original = t.raw[i]
    base = t.cache.load(original["scan_id"],original["points"],original["packed"])
    edited = dict(original, points=original["points"][1:], packed=original["packed"][1:])
    rows = []
    for kind,s in (("off",original),("on",sample),("deletion",edited)):
        full = old.regenerate(s,t.encoder,mapping)
        partial,stats = regenerate_cached(s,t.encoder,mapping,base)
        assert full[0].shape == (16,512,512) and stats["full_fallbacks"] == 0
        diffs = {k:compare_tensors(a,b) for k,a,b in zip(
            ["pointnet16","mask","labels","height","paste"],full,partial)}
        assert all(v["different_values"] == 0 for v in diffs.values())
        assert kind != "on" or stats["recomputed_cells"] > 0
        assert kind != "off" or stats["recomputed_cells"] == 0
        result = model_parity(t,full,partial,False)
        assert result["passed"]
        rows.append(dict(kind=kind,scan=s["scan_id"],stats=stats,diffs=diffs,fp32=result))
    # A stale raw digest must fail closed, as in the production cache reader.
    try:
        t.cache.load(original["scan_id"], edited["points"], edited["packed"])
    except ValueError as error:
        assert "Stale" in str(error)
    else:
        raise AssertionError("Stale cache accepted")
    return rows


def smoke(t, directory, lr):
    synthetic(t)
    jsonfile(PRE/"checkpoint_initialization.json",dict(initial_model=t.initial_hash,ema=old.digest(t.ema_model),
        encoder_state=old.digest(t.encoder),encoder_file=t.cache.spec["encoder"],frozen=True,parameters=28869002,
        optimizer_steps=0, hash_method="SHA256 of state_dict in iteration order, key UTF-8 then contiguous CPU array bytes"))
    t.checking = True
    forwards = []
    hook = t.ema_model.register_forward_hook(lambda *args: forwards.append(1))
    start = time.perf_counter()
    result = old.smoke(t)
    hook.remove()
    assert forwards == [1] and t.last_metrics["validation_batches"] == 1
    assert t.last_metrics["loss"] == t.last_metrics["loss_fixed_aux"]
    assert t.last_metrics["miou"] == t.last_metrics["height_off"]["miou"]
    assert t.raw_stats["regeneration"]["recomputed_cells"] > 0 and t.raw_stats["skipped_optimizer_steps"] == 0
    assert old.digest(t.ema_model) != INITIAL
    result.update(smoke_dir=str(directory),smoke_seconds=time.perf_counter()-start, ema_forwards=1, dual_validation=True,
                  loss_verified=True, synthetic=True, amp="BF16", scaler=type(t.scaler).__name__)
    t.scheduler.step()
    val = t.last_metrics["miou"]
    t.early_stopping.update(val,0)
    t.best_val_epoch = 0
    t._save_checkpoint(0,t.train_metrics["miou"],val)
    for name, key in (("best_val","miou"),("best_small","small_miou"),("best_cp9","cp9_miou")):
        record = torch.load(directory/(name+".path"),map_location="cpu",weights_only=True,mmap=True)
        assert record["selection"]["score"] == t.last_metrics["height_off"][key]
        assert record["early_stopping"]["best_score"] == val
        assert all(torch.equal(v,record["model_ema"][k]) for k,v in record["model"].items())
    assert t.optimizer.param_groups[0]["lr"] == lr[1]
    return result, g.resume_signature(t), t.early_stopping.state_dict(), g.e1f.samples()


def preflight(arch,data,dataset,signature,cache):
    directory = PRE / "smoke"
    if directory.exists():
        directory = PRE / f"smoke_{time.time_ns()}"
    directory.mkdir(exist_ok=False)
    logger.add(directory/"log.txt")
    t = make(directory,arch,data,dataset,signature,cache)
    rates = snapshot(directory,t)
    result, state, stopping, rng = smoke(t,directory,rates)
    t.writer.close()
    del t
    gc.collect()
    torch.cuda.empty_cache()
    t = make(directory,arch,data,dataset,signature,cache)
    try:
        t.resume_latest()
        assert t.start_epoch == 1 and g.resume_signature(t) == state and g.e1f.samples() == rng
        assert t.early_stopping.state_dict() == stopping and t.best_val_iou == stopping["best_score"]
        assert t.optimizer.param_groups[0]["lr"] == rates[1]
        t.train_epoch(t.parser.trainloader,t.model,t.optimizer,1,old.iouEval(20,t.device,[0]),None,limit=1)
        assert all(int(v["step"]) == 7 for v in t.optimizer.state.values())
        assert old.digest(t.encoder) == result["encoder_state"]
        t.ema_model.eval()
        cases = regression(t)
        jsonfile(PRE/"equivalence.json",dict(passed=True, reused_cases=31, original=str(g.RUN/"equivalence.json"),
                original_sha256=old.sha256(g.RUN/"equivalence.json"), tolerance=0, regression=cases))
        jsonfile(PRE/"smoke_test.json",dict(passed=True,identity=signature,resume_passed=True,
               resumed_optimizer_steps=7, rng_restored=True, initial_model=INITIAL, **result))
    finally:
        t.writer.close()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--action",required=True,choices=("smoke","train","resume"))
    cli.add_argument("--dataset",default="SemanticKitti")
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    if args.action == "train" and RUN.exists():
        cli.error("Scratch directory already exists")
    if args.action == "resume" and not (RUN/"latest.path").is_file():
        cli.error("Missing committed latest.path")
    arch,data = recipe()
    signature,cache = check_inputs(args.dataset,args.action=="smoke")
    if args.action == "smoke":
        preflight(arch,data,args.dataset,signature,cache)
        return
    result = read(PRE/"smoke_test.json")
    assert result["passed"] and result["identity"] == signature and result["resume_passed"]
    assert read(PRE/"equivalence.json")["passed"]
    if args.action == "train":
        RUN.mkdir(exist_ok=False)
    with (RUN/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        logger.add(RUN/"log.txt")
        t = make(RUN,arch,data,args.dataset,signature,cache)
        try:
            if args.action == "resume":
                t.resume_latest()
            else:
                snapshot(RUN,t)
                for file in ("equivalence.json","smoke_test.json","cache_compatibility.json"):
                    shutil.copyfile(PRE/file,RUN/file)
            logger.info("E-PN.1h {} PID={} start_epoch={} initial_model={}",args.action,os.getpid(),t.start_epoch,t.initial_hash)
            t.train()
            jsonfile(RUN/"status.json",dict(status="completed",epoch=t.history[-1]["epoch"]))
        except StopAfterCheckpoint as request:
            jsonfile(RUN/"status.json",dict(status="stopped_after_checkpoint",epoch=request.args[0]))
        finally:
            t.writer.close()


if __name__ == "__main__":
    main()
