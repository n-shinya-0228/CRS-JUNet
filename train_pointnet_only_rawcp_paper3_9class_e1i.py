"""E-PN.1i. The cpu action reads only historical artifacts and writes preflight reports."""
import argparse
from collections import Counter
import csv
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
import yaml
from loguru import logger

import train_pointnet_only_rawcp_paper3_9class_e1h as h
from trainer_C2_PNOnly_Paper9_E1i import (Trainer, ComparisonPaused, StopAfterCheckpoint, BASE,
                                        augment, dropout_summary, comparison, stable_seed)
from trainer_C2_PNOnly_Paper9_E1f import jsonfile
from lib.utils.pnonly_rawcp import augment as original_augment, ENCODER
from lib.models.SJNet3_C2_PointNetOnly import SJNet3_C2_PointNetOnly

RUN = BASE.with_name(BASE.name.replace("E1h", "E1i"))
PRE = RUN.with_name(RUN.name + "_preflight")
OVERLAY = Path("config/arch/sjnet_pointnet17_rawcp_paper3_9class_e1i.yaml")
OWN = [Path(__file__).resolve().relative_to(h.ROOT), OVERLAY, Path("lib/trainer/trainer_C2_PNOnly_Paper9_E1i.py")]
old, g, read, INITIAL = h.old, h.g, h.read, h.INITIAL


def recipe():
    arch = yaml.safe_load((BASE/"training_config.yaml").read_text())
    data = yaml.safe_load((BASE/"data_cfg.yaml").read_text())
    assert (arch,data) == h.recipe()
    changes = yaml.safe_load(OVERLAY.read_text())
    assert changes == dict(train=dict(w_decay=.01),raw_copy_paste=dict(probability=.25),
                           input_cell_dropout=dict(probability=.5,erase_rate=.05),comparison_pause_epoch=20)
    for section in ("train", "raw_copy_paste"):
        arch[section].update(changes.pop(section))
    arch.update(changes)
    assert arch["train"]["copy_paste_prob"] == 0 and arch["train"]["max_epochs"] == 70
    return arch,data


def optimizer_groups(optimizer):
    return [dict(weight_decay=p["weight_decay"], betas=p["betas"], eps=p["eps"],
                 parameters=sum(v.numel() for v in p["params"])) for p in optimizer.param_groups]


def cpu(arch,data,dataset):
    from trainer_C2_PointNetOnly import scheduler_preview
    from lib.utils.raw_point_copy_paste_e1e import augment as raw_cp
    torch.manual_seed(0)
    model = SJNet3_C2_PointNetOnly(drop=arch["model"]["dropout"])
    assert old.digest(model) == INITIAL == read(BASE/"metadata.json")["initial_model"]
    optimizer = torch.optim.AdamW(model.parameters(),lr=arch["train"]["lr"],weight_decay=arch["train"]["w_decay"])
    groups = optimizer_groups(optimizer)
    assert groups == [dict(weight_decay=.01,betas=(.9,.999),eps=1e-8,parameters=28869002)]
    assert old.sha256(ENCODER) == read(h.PRE/"checkpoint_initialization.json")["encoder_file"]
    jsonfile(PRE/"checkpoint_initialization.json",dict(cpu_model=INITIAL, groups=groups, scratch=True,
             encoder_file=old.sha256(ENCODER), gpu_verified=False))
    with (BASE/"lr_schedule.csv").open() as stream:
        assert [float(r["train_lr"]) for r in csv.DictReader(stream)] == scheduler_preview(arch["train"],70)[:70]
    with (BASE/"aux_schedule.csv").open() as stream:
        for r in csv.DictReader(stream):
            assert all(float(r[k]) == v for k,v in h.aux_weights(int(r["epoch"])).items())
    prior = read(h.PRE/"cache_compatibility.json")
    root = h.CACHE/h.KEY
    spec = read(root/"spec.json")
    assert spec == prior["source_spec"] and old.sha256(root/"spec.json") == h.KEY
    assert spec["dataset"] == str(Path(dataset).resolve()) and spec["encoder"] == old.sha256(ENCODER)
    assert all(old.sha256(Path(k)) == v for k,v in spec["sources"].items())
    assert all(old.sha256(Path(k)) == v for k,v in read(BASE/"metadata.json")["identity"]["sources"].items())
    assert read(root/"complete.json")==prior["complete"]
    assert old.sha256(root/"manifest.json")==prior["complete"]["manifest_sha256"]
    files = read(root/"manifest.json")
    scans = {f"{seq:02}/{p.stem}" for seq in data["split"]["train"]
             for p in (Path(dataset)/"sequences"/f"{seq:02}"/"velodyne").glob("*.bin")}
    assert len(files)==19130 and set(files)==scans
    for scan, digest in files.items():
        path=root/(scan+".npz")
        if path.stat().st_ctime_ns >= (h.PRE/"cache_compatibility.json").stat().st_mtime_ns:
            assert old.sha256(path)==digest
    assert read(h.PRE/"equivalence.json")["passed"] and read(h.PRE/"regression_extra.json")["passed"]
    assert len(read(g.RUN/"equivalence.json")["samples"])==31
    jsonfile(PRE/"cache_compatibility.json",dict(cpu_passed=True,verified_from=str(h.PRE),
             key=h.KEY,complete=prior["complete"],cache=str(root),gpu_spec_check_pending=True))
    cp = arch["raw_copy_paste"]
    # Probe the actual CP branch without building a scene or sampling any donors.
    calls=0
    class Attempt(Exception):
        pass
    with patch("lib.utils.raw_point_copy_paste_e1e.check_sequence",side_effect=Attempt):
        for i in range(128):
            expected = np.random.default_rng(stable_seed(0,i,"copy_paste")).random()<.25
            try:
                raw_cp(dict(epoch=0,index=i,scan_id="00/000000"),None,None,cp,None)
                assert not expected
            except Attempt:
                assert expected
                calls+=1
    assert 0 < calls < 128
    assert cp["max_objects_per_scan"]==3 and cp["search_budget"]==24
    assert data["split"]==dict(train=[*range(8),9,10],valid=[8],test=list(range(11,22)))
    state=torch.get_rng_state()
    tensors=[torch.ones(c,512,512) for c in (16,1,1,1,1)]
    tensors[2]=torch.arange(512*512).view(512,512)%20
    tensors[3]=tensors[3][0]
    stats=Counter()
    for seed in range(12):
        before, lost=original_augment(tensors,seed)
        replay, count=augment(tensors,seed,dict(probability=.5,erase_rate=.10),Counter())
        assert count==lost and all(torch.equal(a,b) for a,b in zip(before,replay))
        after,_=augment(tensors,seed,arch["input_cell_dropout"],stats)
        assert torch.equal(after[2],before[2]) and (after[1]>=before[1]).all()
        assert torch.equal(after[0][0],after[1][0]) and torch.equal(after[1],after[4])
    assert torch.equal(state,torch.get_rng_state()) and 0 < stats["applied"] < 12
    assert .048 < dropout_summary(stats)["applied_erase_fraction"] < .052
    history=read(BASE/"training_history.json")
    assert [r["valid"] for r in history]==list(map(json.loads,(BASE/"validation_metrics.jsonl").read_text().splitlines()))
    assert len(history)==31 and read(BASE/"status.json")["epoch"]==30
    with (BASE/"donor_usage_counts.csv").open() as stream:
        assert sum(int(r["successful"]) for r in csv.DictReader(stream))==sum(r["cp"]["objects"] for r in history)
    with (BASE/"donor_coverage.csv").open() as stream:
        assert len([r for r in csv.DictReader(stream) if r["group"]=="all"])==31
    test_pause(history,arch,data)
    jsonfile(PRE/"cpu_test.json",dict(passed=True,cp_probe_attempts=calls,cp_probes=128,
             dropout=dropout_summary(stats),resume_epoch=21,lr_schedule_match=True,hash=INITIAL))
    jsonfile(PRE/"E1h_reference.json",comparison(history)["E1h"])
    jsonfile(PRE/"configuration_comparison.json",dict(base=str(BASE),overlay=yaml.safe_load(OVERLAY.read_text()),
             changes={"train.w_decay":[.005,.01],"raw_copy_paste.probability":[.5,.25],
                      "input_cell_dropout.erase_rate":[.10,.05]},amp_change=False,configuration=arch,split=data["split"]))


def test_pause(history,arch,data):
    """Exercise actual save, publication and reload with a tiny CPU state and historical metrics."""
    import trainer_C2_PNOnly_Paper9_E1i as module
    from trainer_C2_PointNetOnly import EarlyStopping,build_scheduler
    from lib.utils.raw_point_copy_paste_e1e import CLASSES
    from unittest.mock import Mock
    with tempfile.TemporaryDirectory(dir=PRE) as tmp:
        t=Trainer.__new__(Trainer)
        t.ARCH,t.DATA,t.root,t.context_mask,t.identity=arch,data,Path(tmp),"c2",{"test":True}
        t.model,t.ema_model=torch.nn.Linear(1,1),torch.nn.Linear(1,1)
        t.optimizer=torch.optim.AdamW(t.model.parameters(),lr=.002,weight_decay=.01)
        t.scheduler=build_scheduler(t.optimizer,arch["train"])
        t.scaler=torch.amp.GradScaler("cpu")
        t.early_stopping=EarlyStopping(**arch["train"]["early_stopping"])
        t.writer=Mock()
        t.groups={c:[dict(donor_id="cpu")] for c in CLASSES}
        t.total_selected={c:Counter(cpu=4) for c in CLASSES}
        t.total_success={c:Counter(cpu=3) for c in CLASSES}
        t.cumulative={}
        t.history,t.best=[],{}
        t.tic=time.perf_counter()
        with patch("report_pnonly_e1f.coverage_plot"), patch.object(module,"rng_state",return_value={"test":1}),patch.object(module,"restore_rng") as restore:
            for r in history[:21]:
                i=r["epoch"]
                t.train_metrics,t.last_metrics,t.raw_stats,t.cover=r["train"],r["valid"],r["cp"],r["coverage"]
                t.epoch_lr=t.optimizer.param_groups[0]["lr"]
                t.optimizer.step()
                t.scheduler.step()
                t.early_stopping.update(t.last_metrics["miou"],i)
                t.best_val_epoch=max(range(i+1),key=lambda n:history[n]["valid"]["miou"])
                try:
                    t._save_checkpoint(i,.1,history[t.best_val_epoch]["valid"]["miou"])
                except ComparisonPaused:
                    assert i==20
                    break
            else:
                raise AssertionError("Missed comparison pause")
            assert read(t.root/"status.json")["status"]=="comparison_paused"
            t.total_selected.clear()
            t.total_success.clear()
            t.scheduler.last_epoch=0
            t.best.clear()
            t.history.clear()
            t.early_stopping.bad_epochs=999
            t.resume_latest()
            assert t.early_stopping.bad_epochs!=999
            assert all(t.total_success[c]["cpu"]==3 and t.total_selected[c]["cpu"]==4 for c in CLASSES)
            restore.assert_called_once_with({"test":1})
            assert t.start_epoch==21 and t.scheduler.last_epoch==21 and len(t.history)==21
            assert t.optimizer.param_groups[0]["lr"]==history[21]["lr"]
            assert len(t.best)==3 and (t.root/"comparison_21.json").is_file()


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
    assert (group["lr"],group["weight_decay"],group["betas"],group["eps"]) == (.0002,.01,(.9,.999),1e-8)
    assert t.cp["probability"] == .25 and t.primary=="height_off"
    assert t.early_stopping.enabled and not t.optimizer.state and not t.history
    jsonfile(directory/"optimizer_groups.json",optimizer_groups(t.optimizer))
    return t


def smoke(t, directory, lr):
    h.synthetic(t)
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
    rates = h.snapshot(directory,t)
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
        cases = h.regression(t)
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
    cli.add_argument("--action",required=True,choices=("cpu","smoke","train","resume"))
    cli.add_argument("--dataset",default="SemanticKitti")
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    if args.action == "train" and RUN.exists():
        cli.error("Scratch directory already exists")
    if args.action == "resume" and not (RUN/"latest.path").is_file():
        cli.error("Missing committed latest.path")
    arch,data = recipe()
    PRE.mkdir(exist_ok=True,parents=True)
    if args.action=="cpu":
        cpu(arch,data,args.dataset)
        print("CPU checks passed")
        return
    assert read(PRE/"cpu_test.json")["passed"]
    assert read(PRE/"configuration_comparison.json")["configuration"] == json.loads(json.dumps(arch))
    signature,cache = h.check_inputs(args.dataset,False)
    signature["experiment"]="E-PN.1i"
    signature["sources"].update({str(p):old.sha256(p) for p in OWN})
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
                h.snapshot(RUN,t)
                for file in ("equivalence.json","smoke_test.json","cache_compatibility.json"):
                    shutil.copyfile(PRE/file,RUN/file)
            logger.info("E-PN.1i {} PID={} start_epoch={} initial_model={}",args.action,os.getpid(),t.start_epoch,t.initial_hash)
            jsonfile(RUN/"status.json",dict(status="running",start_epoch=t.start_epoch))
            t.train()
            jsonfile(RUN/"status.json",dict(status="completed",epoch=t.history[-1]["epoch"]))
        except ComparisonPaused:
            logger.info("Comparison paused after epoch 20")
        except StopAfterCheckpoint as request:
            jsonfile(RUN/"status.json",dict(status="stopped_after_checkpoint",epoch=request.args[0]))
        finally:
            t.writer.close()


if __name__ == "__main__":
    main()
