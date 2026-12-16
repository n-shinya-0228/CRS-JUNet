"""Plan-matched E-PN.1f (not a reproduction of an observed Hybrid E.1f run)."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml
from loguru import logger

import train_pointnet_only_rawcp_paper3_9class as old
from train_c2_pnonly_rawcp import FILES as HOME_SOURCES
from trainer_C2_PointNetOnly import scheduler_preview
from trainer_C2_PNOnly_Paper9_E1f import Trainer, csvfile, jsonfile
from report_pnonly_e1f import RUN, plot

PRE = RUN.with_name(RUN.name+"_bounded_amp_preflight")
DOC = Path("E_PN1F_PROTOCOL.md")
SOURCES = [Path(__file__),DOC,Path("lib/trainer/trainer_C2_PNOnly_Paper9_E1f.py"),
           Path("report_pnonly_e1f.py"),Path("lib/models/SJNet3_PointNet.py"),*old.HOME_FILES,*old.LAB_FILES,
           *HOME_SOURCES,Path("train_pointnet_c2_pnonly.py"),Path("train_c2_pnonly_rawcp.py"),
           Path("report_pnonly_paper9.py"),old.RUN/"arch_cfg.yaml",old.RUN/"data_cfg.yaml"]


def recipe():
    arch,data = old.recipe(24)
    if arch!=yaml.safe_load((old.RUN/"arch_cfg.yaml").read_text()) or data!=yaml.safe_load((old.RUN/"data_cfg.yaml").read_text()):
        raise ValueError("Home E-PN.1e saved recipe differs from source")
    arch["train"].update(lr=.001,min_lr=.00001,wup_epochs=5,cos_epochs=95,max_epochs=100)
    arch["train"]["early_stopping"]["enabled"] = False
    return arch,data


def signature(dataset):
    orig = old.pins(dataset)
    if orig!=json.loads((old.RUN/"metadata.json").read_text())["pins"]:
        raise ValueError("E-PN.1e inputs differ from its formal run")
    return dict(protocol="E.1f plan + verified E.1e implementation",base=orig,
                sources={str(p):old.sha256(p) for p in SOURCES})


def preview(directory,arch):
    lr = scheduler_preview(arch["train"],100)
    expected = [(.0001+.0009*e/5 if e<5 else .00001+.5*(.001-.00001)*(1+np.cos(np.pi*(e-5)/95)))
                for e in range(101)]
    np.testing.assert_allclose(lr,expected,atol=1e-15,rtol=1e-11)
    csvfile(directory/"lr_schedule.csv",[dict(epoch=i,train_lr=lr[i],after_scheduler_step=lr[i+1]) for i in range(100)])
    plot(directory/"lr_schedule.png",list(range(101)),{"LR at boundary (100 = after training)":lr},"Learning rate")
    return lr


def make(directory,arch,data,dataset,identity):
    random.seed(0)
    t = Trainer(arch,data,dataset,str(directory),logger)
    t.identity = identity
    cp = t.cp
    want = {f"enc{i}.net.{j}.drop" for i in range(1,5) for j in (0,1)}|{f"up{i}.drop" for i in range(1,5)}
    drop = {n:m.p for n,m in t.model.named_modules() if isinstance(m,torch.nn.Dropout2d)}
    before = yaml.safe_load((old.RUN/"arch_cfg.yaml").read_text())["model"]["dropout"]
    if (set(drop)!=want or set(drop.values())!={before} or before!=.3 or
            sum(p.numel() for p in t.model.parameters())!=28869002 or not t.use_ema or t.ema_decay!=.99
            or not isinstance(t.optimizer,torch.optim.AdamW) or t.early_stopping.enabled
            or cp["probability"]!=.5 or cp["search_budget"]!=24 or cp["max_objects_per_scan"]!=3
            or {c:len(g) for c,g in t.groups.items()}!=old.EXPECTED or
            t.initial_hash!=json.loads((old.RUN/"metadata.json").read_text())["initial_model"]):
        raise ValueError("Model/seed/CP/training contract mismatch")
    t.drop_table = [dict(module=n,type="Dropout2d",before=before,after=v) for n,v in drop.items()]
    return t


def snapshot(directory,arch,data,t,identity):
    (directory/"training_config.yaml").write_text(yaml.safe_dump(arch,sort_keys=False))
    (directory/"data_cfg.yaml").write_text(yaml.safe_dump(data,sort_keys=False))
    (directory/"used_files.txt").write_text("".join(f"{v}  {p}\n" for p,v in identity["sources"].items()))
    (directory/"E_PN1F_PROTOCOL.md").write_text(DOC.read_text())
    (directory/"E_PN1F_REPORT.md").write_text("# E-PN.1f\n\nNo final results yet. See E_PN1F_PROTOCOL.md for the verified recipe and source lines.\n")
    csvfile(directory/"dropout_modules.csv",t.drop_table)
    jsonfile(directory/"metadata.json",dict(initial_model=t.initial_hash,parameters=28869002,pid=os.getpid(),
            donor_counts=old.EXPECTED,identity=identity,command=sys.argv,gpu=torch.cuda.get_device_name()))
    return preview(directory,arch)


def opt_hash(obj):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            h.update(str((v.shape,v.dtype)).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,(dict,list,tuple)):
            for k,w in v.items() if isinstance(v,dict) else enumerate(v):
                h.update(repr(k).encode())
                visit(w)
        else:
            h.update(repr(v).encode())
    visit(obj)
    return h.hexdigest()


def replay(t):
    _,held = old.split(t.raw.files)
    seen = set()
    for i in held:
        a,b = t.raw[i],t.raw[i]
        old.PaperTrainer.prepare(t,a)
        t.prepare(b)
        for k in ("packed","points","paste_points"):
            np.testing.assert_array_equal(a[k],b[k])
        if a["placement"]!=b["placement"] or a["augmentation_seed"]!=b["augmentation_seed"]:
            raise ValueError("Coverage changed a draw/placement")
        seen.update(p["learning_id"] for p in a["placement"] or [])
        if seen==set(old.EXPECTED):
            return
    raise ValueError("Replay did not exercise every target class")


def samples():
    return [random.random(),np.random.random(),torch.rand(()).item(),torch.rand((),device="cuda").item()]


def smoke(directory,arch,data,args,identity):
    t = make(directory,arch,data,args.dataset,identity)
    lr = snapshot(directory,arch,data,t,identity)
    replay(t)
    result = old.smoke(t)
    if any(m.training for m in t.ema_model.modules() if isinstance(m,torch.nn.Dropout2d)):
        raise ValueError("EMA dropout active during validation")
    if t.raw_stats["scan_order_sha256"]!=json.loads((old.PRE/"smoke/smoke.json").read_text())["stats"]["scan_order_sha256"]:
        raise ValueError("Coverage changed scan order")
    t.scheduler.step()
    val = t.last_metrics["miou"]
    t.early_stopping.update(val,0)
    t.best_val_epoch = 0
    t._save_checkpoint(0,t.train_metrics["miou"],val)
    initial,encoder = t.initial_hash,old.digest(t.encoder)
    state = [old.digest(t.model),old.digest(t.ema_model),opt_hash(t.optimizer.state_dict()),opt_hash(t.scheduler.state_dict()),
             opt_hash(t.scaler.state_dict()),t.cover,t.best]
    rng_draw = samples()
    t.writer.close()
    del t
    gc.collect()
    torch.cuda.empty_cache()
    t = make(directory,arch,data,args.dataset,identity)
    t.resume_latest()
    if (t.start_epoch!=1 or samples()!=rng_draw or t.optimizer.param_groups[0]["lr"]!=lr[1]
            or [old.digest(t.model),old.digest(t.ema_model),opt_hash(t.optimizer.state_dict()),
                opt_hash(t.scheduler.state_dict()),opt_hash(t.scaler.state_dict()),t.history[-1]["coverage"],t.best]!=state):
        raise ValueError("Resume state differs")
    for c in old.EXPECTED:
        if len(t.total_success[c])!=state[-2][str(c)]["cum_unique_success"]:
            raise ValueError("Resume coverage differs")
    t.train_epoch(t.parser.get_train_set(),t.model,t.optimizer,1,old.iouEval(20,t.device,[0]),None,limit=1)
    if (any(int(v["step"])!=7 for v in t.optimizer.state.values()) or old.digest(t.encoder)!=encoder
            or not all((directory/(n+".path")).is_file() for n in ("latest","best_val","best_small","best_cp9"))):
        raise ValueError("Resumed optimizer/encoder/checkpoint failure")
    t.writer.close()
    jsonfile(directory/"smoke.json",dict(passed=True,initial_model=initial,identity=identity,
                resumed_epoch=1,resumed_optimizer_steps=7,rng_restored=True,all_class_replay_identical=True,**result))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--action",choices=("smoke","train","resume"),required=True)
    cli.add_argument("--dataset",default="SemanticKitti")
    cli.add_argument("--preflight",type=Path,default=PRE)
    args = cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4)
    arch,data = recipe()
    identity = signature(args.dataset)
    old.verify_gate(args.dataset)
    for row in json.loads((old.DB/"manifest.json").read_text()):
        if old.sha256(old.DB/row["file"])!=row["sha256"]:
            raise ValueError("Changed new-class donor: "+row["donor_id"])
    if args.action=="smoke":
        args.preflight.mkdir(parents=True,exist_ok=False)
        logger.add(args.preflight/"log.txt")
        smoke(args.preflight,arch,data,args,identity)
        return
    report = json.loads((args.preflight/"smoke.json").read_text())
    if not report["passed"] or report["identity"]!=identity:
        raise ValueError("Missing or stale E-PN.1f smoke")
    if args.action=="train":
        RUN.mkdir(parents=True,exist_ok=False)
    with (RUN/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logger.add(RUN/"log.txt")
        t = make(RUN,arch,data,args.dataset,identity)
        if args.action=="resume":
            t.resume_latest()
        else:
            snapshot(RUN,arch,data,t,identity)
        if t.initial_hash!=report["initial_model"]:
            raise ValueError("Scratch initial hash mismatch")
        try:
            logger.info("E-PN.1f {} PID={} start_epoch={} init={}",args.action,os.getpid(),t.start_epoch,t.initial_hash)
            t.train()
            if len(t.history)!=100 or t.history[-1]["epoch"]!=99:
                raise RuntimeError("Did not finish 100 epochs")
            from report_pnonly_e1f import render
            render(RUN)
        finally:
            t.writer.close()


if __name__=="__main__":
    main()
