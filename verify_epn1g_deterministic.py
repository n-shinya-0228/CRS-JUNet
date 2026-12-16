"""Bounded lab-style Full/Partial parity and end-to-end BS2 timing. No corpus build."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
from threading import Event, Thread
import time
from unittest.mock import patch

import numpy as np
import torch

import verify_epn1g_regeneration as legacy
from lib.utils.epn1g_scan_cache import ScanCache, regenerate_cached
from lib.utils import pnonly_rawcp
from lib.utils.raw_point_copy_paste_e0c import stable_seed
from trainer_C2_PNOnly_Paper9 import NineCounts
from trainer_C2_PNOnly_Paper9_E1f import BoundedGradScaler
from verify_epn1g_cache import PREFLIGHT, sha256

LAB = "0c2b0974b1bfaecd49b9131c4a9fe9d2b2bcbc09"
MEASURED_BATCHES = 12
WARMUP_BATCHES = 3
EPOCH = 15


def validation_identity(dataset_root):
    scripts = [*legacy.SOURCES, Path(__file__).resolve(), Path("lib/utils/epn1g_scan_cache.py")]
    return dict(dataset=str(Path(dataset_root).resolve()), encoder_sha256=sha256(pnonly_rawcp.ENCODER),
                comparison_ema_sha256=sha256(legacy.CHECKPOINT), lab_commit=LAB,
                sources={p.name:sha256(p) for p in scripts})


def hashed(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def compare_tensors(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError(f"Different tensor layouts {left.shape} {left.dtype}, {right.shape} {right.dtype}")
    with torch.no_grad():
        # Fast path avoids allocating dense float deltas when the two outputs match.
        lhs=left.contiguous().view(torch.uint8)
        rhs=right.contiguous().view(torch.uint8)
        if torch.equal(lhs,rhs):
            return dict(max_abs=0.,mean_abs=0.,different_cells=0,different_values=0)
        diff=(left.float()-right.float()).abs()
        different=(lhs!=rhs).reshape(*left.shape,left.element_size()).any(-1)
        return dict(max_abs=diff.max().item(),mean_abs=diff.mean().item(),
                    different_cells=different.reshape(-1,*diff.shape[-2:]).any(0).sum().item(),
                    different_values=different.sum().item())


@torch.no_grad()
def model_parity(t, a, b, bf16):
    outputs=[]
    for sample in (a,b):
        x,mask,y,paste=legacy.collate([sample],t.device)
        target=t._compute_boundary_gt(y)*mask
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out=t.ema_model(x)
            loss=t._mix_losses(out,y,target,mask,paste_mask=paste)
        outputs.append((out,float(loss),target))
    (left,loss_a,target_a),(right,loss_b,target_b)=outputs
    expected={"logits","aux2","aux4","aux8","boundary"}
    if set(left)!=expected or set(right)!=expected:
        raise ValueError("Unexpected auxiliary/boundary heads")
    heads={name:compare_tensors(left[name],right[name]) for name in sorted(expected)}
    heads["boundary_target"]=compare_tensors(target_a,target_b)
    return dict(heads=heads,full_loss=loss_a,partial_loss=loss_b,loss_abs=abs(loss_a-loss_b),
                passed=loss_a==loss_b and math.isfinite(loss_a) and all(v["different_values"]==0 for v in heads.values()))


def bounded_base(cache,t,original,seen):
    scan=original["scan_id"]
    if scan not in seen and len(seen)>=64:
        raise RuntimeError("Bounded verifier is limited to 64 distinct raw scans")
    path=cache.path(scan)
    if not path.exists() and cache.writable:
        cache.build(scan,original["points"],original["packed"],t.encoder)
    seen.add(scan)
    return cache.load(scan,original["points"],original["packed"])


def parity(t,root,cache,report,save,seen):
    mapping=t.DATA["learning_map"]
    protected={}
    for kind,s,expected in legacy.cases(t):
        original=t.raw[s["index"]]
        scan=s["scan_id"]
        protected[scan]=legacy.file_hashes(root,s)
        base=bounded_base(cache,t,original,seen)
        # This input includes the exact CP decisions made by the inherited real placement.
        full=pnonly_rawcp.regenerate(s,t.encoder,mapping)
        partial,timing=regenerate_cached(s,t.encoder,mapping,base)
        names=("pointnet16","observation_mask","semantic_label","height","paste_mask")
        diffs={k:compare_tensors(a,b) for k,a,b in zip(names,full,partial)}
        aug_a,drop_a=pnonly_rawcp.augment(full,s["augmentation_seed"])
        aug_b,drop_b=pnonly_rawcp.augment(partial,s["augmentation_seed"])
        aug={k:compare_tensors(a,b) for k,a,b in zip(names,aug_a,aug_b)}
        occupied=np.flatnonzero(full[1].numpy().ravel())
        regenerate_count=len(np.intersect1d(occupied,expected))
        structural=(timing["changed_cells"]==len(expected) and timing["recomputed_cells"]==regenerate_count
                    and timing["cached_reused_cells"]+regenerate_count==timing["observed_cells"]==len(occupied)
                    and timing["full_fallbacks"]==0)
        fp32=model_parity(t,aug_a,aug_b,False)
        bf16=model_parity(t,aug_a,aug_b,True)
        passed=(structural and drop_a==drop_b and all(v["different_values"]==0 for v in [*diffs.values(),*aug.values()])
                and fp32["passed"] and bf16["passed"])
        row=dict(scan=scan,case=kind,tags=s.get("tags",[]),objects=len(s["placement"] or []),
                 original_files=protected[scan], cache_sha256=sha256(cache.path(scan)),post_cp_raw_sha256=hashed(s["points"]),
                 post_cp_labels_sha256=hashed(s["packed"]),stats=timing,expected_changed_cells=len(expected),
                 counts_passed=structural,full_partial=diffs,after_augmentation=aug,fp32=fp32,bf16=bf16,passed=passed)
        if diffs["pointnet16"]["different_values"]:
            mismatch=(full[0]!=partial[0]).reshape(16,-1)
            locations=mismatch.nonzero()
            row["mismatch_examples"]=[dict(channel=int(ch),cell=int(ix),edited=bool(ix.item() in expected),
                                             full=full[0].view(16,-1)[ch,ix].item(),partial=partial[0].view(16,-1)[ch,ix].item())
                                       for ch,ix in locations[:12]]
        report["samples"].append(row)
        save()
        print(f"{kind} {scan} exact={passed} dirty={len(expected)}",flush=True)
    report["sample_inputs_unchanged"]=all(h==legacy.file_hashes(root,dict(scan_id=k)) for k,h in protected.items())
    report["parity_passed"]=report["sample_inputs_unchanged"] and all(r["passed"] for r in report["samples"])
    save()


def loader(t):
    t.raw.epoch=EPOCH
    dl=t.parser.get_train_set()
    dl.generator.manual_seed(stable_seed(EPOCH,0,"scan_order"))
    return iter(dl)


def reset(t, weights):
    for model in (t.model,t.ema_model):
        model.load_state_dict(weights)
    t.model.train()
    t.batch_index=0
    t.optimizer.state.clear()
    t.optimizer.zero_grad(set_to_none=True)
    t.scaler=BoundedGradScaler("cuda")
    t.stepped=False
    t.exhaust.clear()
    for counter in t.selected.values():
        counter.clear()
    torch.manual_seed(0)
    t.w_aux2,t.w_aux4,t.w_aux8=.2,.1,.1  # same E-PN.1g epoch-15 objective for both branches


def prepare(t,cache,batch,mode,stats,counts):
    mapping=t.DATA["learning_map"]
    rows=[]
    for s in batch:
        if mode=="partial":
            base=cache.load(s["scan_id"],s["points"],s["packed"])
        start=time.perf_counter()
        t.prepare(s)
        torch.cuda.synchronize()
        stats["raw_copy_paste_seconds"]+=time.perf_counter()-start
        stats["raw_worker_seconds"]+=s["stats"]["worker_seconds"]
        if mode=="partial":
            values,dt=regenerate_cached(s,t.encoder,mapping,base)
        else:
            dt=Counter()
            original=pnonly_rawcp.regenerate_hybrid
            def capture(*args):
                r=original(*args)
                tm=r["timing"]
                dt.update(projection_seconds=tm["preprocessing_seconds"],pointnet_seconds=tm["pointnet_forward_seconds"])
                return r
            start=time.perf_counter()
            with patch.object(pnonly_rawcp,"regenerate_hybrid",capture):
                values=pnonly_rawcp.regenerate(s,t.encoder,mapping)
            dt["total_seconds"]=time.perf_counter()-start
            dt["observed_cells"]=dt["recomputed_cells"]=int(values[1].sum())
        stats.update(dt)
        counts.t["paste_cells_before_aug"]+=int(values[-1].sum())
        values,lost=pnonly_rawcp.augment(values,s["augmentation_seed"])
        counts.add(s,values[-1],lost)
        rows.append(values)
    return [torch.stack(v).to(t.device) for v in zip(*rows)]


def step(t, vals, evaluator):
    point,mask,label,height,paste=vals
    x=torch.cat([point,mask],1)
    boundary=t._compute_boundary_gt(label)*mask
    t.optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        out=t.model(x)
        loss=t._mix_losses(out,label,boundary,mask,paste_mask=paste)
    t.scaler.scale(loss).backward()
    t.scaler.unscale_(t.optimizer)
    norm=torch.nn.utils.clip_grad_norm_(t.model.parameters(),5.)
    t.scaler.step(t.optimizer)
    t.scaler.update()
    t._update_ema()
    with torch.no_grad():
        pred=out["logits"].argmax(1)
        low=height*5.+1.<-.8
        pred[(pred==7)&low]=2
        pred[(pred==8)&low]=3
        evaluator.addBatch(pred,label)
        evaluator.getacc().item()
        evaluator.getIoU()[0].item()
    if not torch.isfinite(norm) or not torch.isfinite(loss):
        raise RuntimeError("Non-finite losses or gradients during paired benchmark")
    return loss.item()


def telemetry(events,stop):
    while not stop.is_set():
        result=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],
                              capture_output=True,text=True,check=False)
        if result.returncode==0:
            try:
                events.append(tuple(map(int,result.stdout.strip().split(","))))
            except ValueError:
                pass
        stop.wait(.3)


def benchmark(t,cache,report,save,seen):
    count=WARMUP_BATCHES+MEASURED_BATCHES
    batch_ids=[]
    seed=loader(t)
    for batch in islice(seed,count):
        batch_ids.append([s["scan_id"] for s in batch])
        for s in batch:
            bounded_base(cache,t,s,seen)
    del seed
    reference={k:v.detach().cpu().clone() for k,v in t.model.state_dict().items()}
    rows=[]
    per_batch=[]
    for block,mode in enumerate(("full","partial","partial","full")):
        reset(t,reference)
        dl=loader(t)
        evaluator=legacy.baseline.old.iouEval(20,t.device,[0])
        counts=NineCounts()
        readings=[]
        done=Event()
        monitor=Thread(target=telemetry,args=(readings,done),daemon=True)
        try:
            for i in range(count):
                if i==WARMUP_BATCHES:
                    monitor.start()
                dt=Counter()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                batch=next(dl)
                vals=prepare(t,cache,batch,mode,dt,counts)
                torch.cuda.synchronize()
                now=time.perf_counter()
                loss=step(t,vals,evaluator)
                torch.cuda.synchronize()
                end=time.perf_counter()
                scans=[s["scan_id"] for s in batch]
                digests=[(hashed(s["points"]),hashed(s["packed"]),s["placement"]) for s in batch]
                if scans!=batch_ids[i]:
                    raise ValueError("Matched benchmark scan order differs")
                if block==0:
                    per_batch.append(digests)
                elif digests!=per_batch[i]:
                    raise ValueError("Post-CP scans/labels/proposals differ between timing arms")
                if i>=WARMUP_BATCHES:
                    rows.append(dict(block=block, mode=mode, iteration=i, scans=scans,loss=loss,
                                 stats=dict(dt),data_seconds=now-begin,step_seconds=end-now,seconds=end-begin,
                                 gpu_utilization_percent=readings[-1][0] if readings else None,
                                 gpu_used_MiB=readings[-1][1] if readings else None,
                                 peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                                 peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
                del vals,batch
        finally:
            done.set()
            if monitor.ident is not None:
                monitor.join()
            del dl
        report["benchmark_rows"]=rows
        save()
        print(f"benchmark {block} {mode} {mean(r['seconds'] for r in rows if r['block']==block):.3f} s/batch",flush=True)
    summary={}
    for mode in ("full","partial"):
        group=[r for r in rows if r["mode"]==mode]
        totals=Counter()
        for r in group:
            totals.update(r["stats"])
        summary[mode]=dict(
            mean_seconds=mean(r["seconds"] for r in group),median_seconds=median(r["seconds"] for r in group),
            mean_data_seconds=mean(r["data_seconds"] for r in group),mean_step_seconds=mean(r["step_seconds"] for r in group),
            mean_scan_seconds={k:totals[k]/(len(group)*2) for k in ("raw_copy_paste_seconds","cache_seconds",
                               "projection_seconds","pointnet_seconds","changed_detection_seconds","total_seconds")},
            cells={k:totals[k] for k in ("observed_cells","recomputed_cells","cached_reused_cells","full_fallbacks")},
            gpu_utilization_percent=mean(r["gpu_utilization_percent"] for r in group if r["gpu_utilization_percent"] is not None)
                                   if any(r["gpu_utilization_percent"] is not None for r in group) else None,
            peak_allocated_GiB=max(r["peak_allocated_GiB"] for r in group),peak_reserved_GiB=max(r["peak_reserved_GiB"] for r in group))
    report["summary"]=summary
    report["speed_passed"]=all(summary["partial"][k]<summary["full"][k] for k in ("mean_seconds","median_seconds"))
    save()


def main(root,preflight,cache_parent,parity_only):
    production=cache_parent is not None
    if not production and not parity_only:
        raise ValueError("The sample-only diagnostic requires --parity-only")
    directory=preflight/("lab_deterministic" if production else "lab_deterministic_sample")
    directory.mkdir(parents=True,exist_ok=True)
    arch,data=legacy.baseline.recipe()
    torch.set_num_threads(4)
    t=legacy.baseline.make(directory,arch,data,str(root),{})
    cache=ScanCache(cache_parent if production else directory/"sample_cache",root,data["learning_map"],t.device,create=not production)
    complete=cache.require_complete() if production else None
    seen=set()
    state=torch.load(legacy.CHECKPOINT,mmap=True,map_location="cpu",weights_only=True)
    t.ema_model.load_state_dict(state["model_ema"])
    t.ema_model.eval()
    t.w_aux2,t.w_aux4,t.w_aux8=.2,.1,.1
    report=dict(identity=validation_identity(root),cache_key=cache.key,cache_root=str(cache.root),passed=False,
                parity_passed=False,speed_passed=False,gpu=torch.cuda.get_device_name(),
                comparison_ema_epoch=state["epoch"],samples=[],exact_tolerance=0,
                training_timing=dict(batch_size=2,epoch=EPOCH,order=["full","partial","partial","full"],
                                     warmup_batches_per_block=WARMUP_BATCHES,measured_batches_per_block=MEASURED_BATCHES,
                                     include="native loader, CP, input preparation, coverage counting, BF16 forward/backward, AdamW, scaler, EMA and training metrics"),
                sample_cap=64,cache_scope="complete production" if production else "bounded diagnostic",
                complete=complete,manifest_sha256=complete["manifest_sha256"] if production else None)
    del state
    def save():
        legacy.save(directory,report)
    try:
        parity(t,root,cache,report,save,seen)
        if not parity_only:
            benchmark(t,cache,report,save,seen)
        report["passed"]=report["parity_passed"] and report["speed_passed"]
    except Exception as exc:
        report["error"]=repr(exc)
        raise
    finally:
        t.writer.close()
        report["cached_samples"]=len(seen)
        save()
    print(json.dumps({k:report[k] for k in ("passed","parity_passed","speed_passed","summary") if k in report},indent=2),flush=True)
    if not (report["parity_passed"] if parity_only else report["passed"]):
        raise SystemExit("Bounded deterministic preflight did not pass")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",type=Path,default=Path("SemanticKitti"))
    cli.add_argument("--preflight",type=Path,default=PREFLIGHT)
    cli.add_argument("--cache-parent",type=Path,help="Read-only parent containing a sealed 19,130-scan deterministic cache")
    cli.add_argument("--parity-only",action="store_true",help="Skip timing and the formal launch gate")
    args=cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    main(args.dataset.resolve(),args.preflight,args.cache_parent,args.parity_only)
