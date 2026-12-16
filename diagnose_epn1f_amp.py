"""Replay the legacy epoch-22 AMP failure in isolation and compare scales on one graph."""
import argparse
from collections import deque
from itertools import islice
import json
import os
from pathlib import Path

import torch

import train_pointnet_only_rawcp_paper3_9class_e1f as run
from trainer_C2_PNOnly_Paper9_E1f import restore_rng
from lib.utils.pnonly_rawcp import regenerate,augment
from lib.utils.raw_point_copy_paste_e0c import stable_seed


class ReplayLimitReached(Exception):
    pass


def probe(t,folder):
    """Same forward graph, different loss multipliers; no optimizer updates."""
    t.model.train()
    t.raw.epoch = 22
    loader = t.parser.get_train_set()
    loader.generator.manual_seed(stable_seed(22,0,"scan_order"))
    saved = t.scaler.get_scale()
    params = dict(t.model.named_parameters())
    results = []
    for batch in islice(loader,12):
        inputs = []
        for s in batch:
            t.prepare(s)
            inputs.append(augment(regenerate(s,t.encoder,t.DATA["learning_map"]),s["augmentation_seed"])[0])
        point,mask,label,_,paste = [torch.stack(z).to(t.device) for z in zip(*inputs)]
        boundary = t._compute_boundary_gt(label)*mask
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            outputs = t.model(torch.cat([point,mask],1))
            loss = t._mix_losses(outputs,label,boundary,mask,paste_mask=paste)
        r = dict(scans=[s["scan_id"] for s in batch],loss=float(loss.detach()),scales={})
        # Last two values are stress tests, not the recorded failure's scale.
        for scale in (1.,65536.,saved,2*saved,2.**125,2.**127):
            gs = torch.autograd.grad(loss*scale,tuple(params.values()),retain_graph=(scale!=2.**127),allow_unused=True)
            bad = [k for k,g in zip(params,gs) if g is not None and not g.isfinite().all()]
            r["scales"][str(scale)] = dict(nonfinite_count=len(bad),first_names=bad[:5])
            del gs
        if not torch.isfinite(loss) or any(r["scales"][str(v)]["nonfinite_count"] for v in (1.,65536.)):
            raise RuntimeError(f"Invalid unscaled or bounded gradients: {r}")
        results.append(r)
    run.jsonfile(folder/"scale_probe.json",dict(saved_scale=saved,batches=results))
    print({k:sum(bool(row["scales"][k]["nonfinite_count"]) for row in results) for k in results[0]["scales"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--scale-probe",action="store_true")
    args = cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4)
    args.output.mkdir(exist_ok=False,parents=True)
    arch,data = run.recipe()
    weights = torch.load(run.RUN/"latest.path",map_location="cpu",weights_only=True,mmap=True)
    if weights["epoch"]!=21 or weights["arch_cfg"]!=arch or weights["data_cfg"]!=data:
        raise ValueError("Expected saved epoch 21 from this run")
    t = run.make(args.output,arch,data,"SemanticKitti",run.signature("SemanticKitti"))
    t.model.load_state_dict(weights["model"])
    t.ema_model.load_state_dict(weights["model_ema"])
    t.optimizer.load_state_dict(weights["optim"])
    t.scheduler.load_state_dict(weights["scheduler"])
    # Explicitly replay the unbounded scaler, even if the production trainer is repaired.
    t.scaler = torch.amp.GradScaler("cuda")
    t.scaler.load_state_dict(weights["scaler"])
    restore_rng(weights["rng"])
    del weights
    t.current_epoch = 22
    if args.scale_probe:
        try:
            probe(t,args.output)
        finally:
            t.writer.close()
        return
    before = {"batch":-1}
    scan_ids = deque(maxlen=2)
    prepare,loss_fn = t.prepare,t._mix_losses
    def remember_scan(s):
        scan_ids.append(s["scan_id"])
        return prepare(s)
    def remember_input(model,inputs):
        before.update(batch=before["batch"]+1,x=inputs[0].detach(),rng=torch.cuda.get_rng_state(),
                      buffers={k:b.clone() for k,b in model.named_buffers() if
                               k.endswith(("running_mean","running_var","num_batches_tracked"))},
                      scale=t.scaler.get_scale())
        if before["batch"]>=3000:
            raise ReplayLimitReached
    def remember_loss(outs,*args,**kwargs):
        loss = loss_fn(outs,*args,**kwargs)
        before.update(args=args,kwargs=kwargs,loss=float(loss.detach()))
        return loss
    handle = t.model.register_forward_pre_hook(remember_input)
    t.prepare = remember_scan
    t._mix_losses = remember_loss
    try:
        t.train_epoch(t.parser.get_train_set(),t.model,t.optimizer,22,run.old.iouEval(20,t.device,[0]),None,report=500)
    except ReplayLimitReached:
        run.jsonfile(args.output/"diagnosis.json",dict(reproduced=False,epoch=22,successful_updates=3000,
                     scale_at_end=before["scale"]))
        return
    except FloatingPointError as exc:
        if "Optimizer skipped" not in str(exc):
            raise
        print("Reproduced",before["batch"],list(scan_ids),before["loss"],before["scale"],flush=True)
    else:
        raise RuntimeError("Expected a skipped update")
    finally:
        handle.remove()
        t.writer.close()
    t.optimizer.zero_grad(set_to_none=True)
    for k,b in t.model.named_buffers():
        if k in before["buffers"]:
            b.copy_(before["buffers"][k])
    torch.cuda.set_rng_state(before["rng"])
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        outputs = t.model(before["x"])
        loss = loss_fn(outputs,*before["args"],**before["kwargs"])
    params = dict(t.model.named_parameters())
    report = dict(reproduced=True,batch=before["batch"],epoch=22,scan_ids=list(scan_ids),loss=before["loss"],
                  replay_loss=float(loss.detach()),scale_comparison={})
    for scale in (before["scale"],65536.,1.):
        grads = torch.autograd.grad(loss*scale,tuple(params.values()),retain_graph=(scale!=1.),allow_unused=True)
        bad = [k for k,g in zip(params,grads) if g is not None and not g.isfinite().all()]
        report["scale_comparison"][str(scale)] = dict(nonfinite_parameters=bad,finite=not bad)
        del grads
    run.jsonfile(args.output/"diagnosis.json",report)
    if (report["scale_comparison"][str(before["scale"])]["finite"]
            or not all(report["scale_comparison"][str(v)]["finite"] for v in (65536.,1.))):
        raise RuntimeError("Overflow not isolated to the loss scale; do not resume on this evidence")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
