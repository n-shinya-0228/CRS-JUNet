"""GPU preflight for E.1g. A failed comparison never authorizes scratch training."""
import argparse
import copy
import gc
import itertools
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
import zipfile
from contextlib import ExitStack
from unittest.mock import patch

from train_pointnet_e1g import (
    RUN, STOP, CONFIG, FILES, Trainer, E1f, ResumeTrainer, recipe, deterministic_encoder,
    reconstruct, augmentation, torch, np, yaml, sha256, atomic_json, Path,
)
from lib.utils.raw_point_copy_paste_e0b import regenerate_hybrid
from lib.utils.partial_regen_e1g import digest
from trainer_PointNet_RawCopyPaste_E1 import state_digest
from trainer_PointNet_SharedSoftAlpha_D5 import nested_digest


def require(value, message):
    if not value: raise AssertionError(message)


def base(t,s):
    path=t.cache.root/(s["scan_id"]+".npz")
    new=not path.exists()
    with deterministic_encoder():
        result=t.cache.get(s["scan_id"],s["points"],s["packed"],t.encoder,t.data["learning_map"],build=True)
    if new:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    return result


def seed_generation(t):
    # Never repair an older attempt in place. Link immutable records, not tmp files.
    parents=[RUN/"feature_cache",*sorted((RUN/"cache_generations").iterdir())]
    skipped=[]
    linked=linked_bytes=0
    for parent in parents:
        old=parent/t.cache.key
        if old==t.cache.root or not old.is_dir(): continue
        if json.loads((old/"spec.json").read_text())!=json.loads((t.cache.root/"spec.json").read_text()):
            raise ValueError("Cache specification mismatch: "+str(old))
        for p in sorted(old.glob("*/*.npz")):
            dest=t.cache.root/p.relative_to(old)
            if dest.exists():continue
            try:
                with zipfile.ZipFile(p) as archive:
                    if archive.testzip() is not None: raise zipfile.BadZipFile("CRC mismatch")
                with np.load(p,allow_pickle=False) as record:
                    scan=str(p.relative_to(old).with_suffix(""))
                    if str(record["scan"])!=scan or str(record["key"])!=t.cache.key:
                        raise ValueError("identity mismatch")
            except (zipfile.BadZipFile,EOFError,KeyError,ValueError) as exc:
                skipped.append(dict(path=str(p),bytes=p.stat().st_size,error=str(exc)))
                continue
            dest.parent.mkdir(exist_ok=True)
            os.link(p,dest)
            linked+=1
            linked_bytes+=p.stat().st_size
    atomic_json(t.output/"cache_intake.json",dict(linked=linked,linked_bytes=linked_bytes,skipped=skipped))
    print(f"Cache intake: linked {linked} valid records; skipped {len(skipped)} invalid records",flush=True)
    return dict(linked=linked,linked_bytes=linked_bytes,invalid=len(skipped))


def compare(t,b,s,retained=None,model=False):
    p,l,m=s["points"],s["packed"],s["paste_points"]
    with deterministic_encoder():
        a=regenerate_hybrid(p,l,t.encoder,t.data["learning_map"],m)
        r=reconstruct(b,p,l,m,t.encoder,t.data["learning_map"],retained=retained)
    index=np.full(len(p),-1,np.int32)
    index[a["valid_points"]]=a["point_cell_ids"]
    np.testing.assert_array_equal(index,r["point_index"])
    np.testing.assert_array_equal(a["cell_ids"],r["cell_ids"])
    for k in ("label","mask","paste_mask","hybrid24"):
        if not torch.equal(a[k],r[k]):
            delta=(a[k]-r[k]).abs()
            raise AssertionError(f"{s['scan_id']} {k}: shape={delta.shape}, max={delta.max()}, "
                                 f"unequal/channel={delta.reshape(-1,512*512).count_nonzero(1).tolist()}")
    x,y,pm=augmentation(a,s["augmentation_seed"])
    u,v,q=augmentation(r,s["augmentation_seed"])
    for one,two in zip((x,y,pm),(u,v,q)):
        torch.testing.assert_close(one,two,rtol=0,atol=0)
    by=t.boundary(y[None].cuda(),x[None,23:24].cuda())
    bv=t.boundary(v[None].cuda(),u[None,23:24].cuda())
    require(torch.equal(by,bv),"Sobel mismatch")
    if model:
        with torch.no_grad(),torch.random.fork_rng(devices=[0]),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            cuda=torch.cuda.get_rng_state()
            out_a=t.model(x[None].cuda())
            torch.cuda.set_rng_state(cuda)
            out_b=t.model(u[None].cuda())
            for k in out_a:
                torch.testing.assert_close(out_a[k],out_b[k],rtol=0,atol=0)
            la=E1f._mix_losses(t,out_a,y[None].cuda(),by,x[None,23:24].cuda(),pm[None].cuda())
            lb=t._mix_losses(out_b,v[None].cuda(),bv,u[None,23:24].cuda(),q[None].cuda())
            torch.testing.assert_close(la,lb,rtol=0,atol=0)
    return dict(scan=s["scan_id"],dirty=r["dirty"],recomputed=r["expanded"],reused=r["reused"],
                model_checked=model,raw_sha256=digest(p,l))


def equivalence(t):
    coverage=set()
    rows=[]
    # Spread cases across sequences, not just neighboring frames.
    for i in range(2000):
        raw=t.dataset[(i*1543)%len(t.dataset)]
        s=copy.deepcopy(raw)
        t.prepare(s)
        places=s["placement"] or []
        cases={f"n{len(places)}",*(f"class{p['learning_id']}" for p in places)}
        if not places: cases.add("failed" if s["stats"]["attempted_scans"] else "off")
        if not cases-coverage: continue
        ref=copy.deepcopy(raw)
        E1f.prepare(t,ref)
        for k in ("packed","points","paste_points"): np.testing.assert_array_equal(s[k],ref[k])
        require(s["placement"]==ref["placement"] and s["donor_events"]==ref["donor_events"],"Proposal changed")
        b=base(t,raw)
        row=compare(t,b,s,model=True)
        coverage.update(cases)
        rows.append(dict(row,cases=sorted(cases)))
        print("A/B",rows[-1],flush=True)
        if i==0:
            # Simulated occlusion/removal and movement across -pi/+pi. E.1f itself never removes originals.
            c=b["cells"][len(b["cells"])//2]
            keep=b["index"]!=c
            edited=copy.copy(raw)
            extra=np.array([[-12.25,-.001,0.,1.75],[-12.25,.001,.1,.2]],np.float32)
            edited.update(points=np.concatenate((raw["points"][keep],extra)),
                          packed=np.r_[raw["packed"][keep],raw["packed"][:2]],
                          paste_points=np.arange(int(keep.sum())+2)>=keep.sum())
            test=compare(t,b,edited,retained=keep,model=True)
            require(c not in (122*512,122*512+511),"Test must empty an old cell")
            rows.append(dict(test,cases=["deletion","empty","move","angular_seam","changed_global_max"]))
        wanted={"off","failed","n0","n1","n2","n3",*(f"class{c}" for c in t.cover.ids)}
        if wanted<=coverage: return rows
    raise AssertionError("Missing A/B cases: "+str(wanted-coverage))


def smoke(t,folder):
    schedule={}
    for epoch,r in ((0,1),(10,1),(15,2/3),(20,1/3),(25,0),(30,0)):
        t.set_epoch_weights(epoch)
        np.testing.assert_allclose([t.w_aux2,t.w_aux4,t.w_aux8],[.30*r,.15*r,.10],rtol=0,atol=1e-15)
        schedule[epoch]=t.weights()
    t.set_epoch_weights(15)
    # Synthetic history for a mid-decay resume test, not a formal training checkpoint.
    # Exercise the real sequential observer before advancing to epoch 15.
    for e in range(15):
        t.cover.add(e,[],[],dict(class_attempts={},class_successes={},attempted_scans=0))
    batch=next(iter(t.loader(15)))
    for s in batch: base(t,s)
    loss,_,_,diag=t.update(batch)
    require(diag["gradient_norm"]>0 and np.isfinite(loss) and t.scaler.get_scale()==65536,"AMP smoke")
    require(not t.encoder.training and not any(p.requires_grad or p.grad is not None for p in t.encoder.parameters()),"encoder")
    pasted=sum(len(s["donor_events"][1]) for s in batch)
    require(pasted==sum(t.cover.total["pasted"].values()),"Donor coverage")
    partial=dict(meters=dict(scans=3,components=t.last_components.copy()),epoch_seconds=1.)
    t.checkpoint(15,1,partial)
    def state():
        return [state_digest(m.state_dict()) for m in (t.model,t.ema_model)]+[
            nested_digest(t.optimizer.state_dict()),t.scheduler.state_dict(),t.scaler.state_dict(),copy.deepcopy(t.cover.state())]
    before=state()
    t.set_epoch_weights(0)
    t.restore(folder/"latest.path")
    require(before==state() and t.next_epoch==15 and t.next_batch==1 and t.weights()==schedule[15],"Resume")
    require(t.partial==partial and t.scaler.state_dict()["growth_interval"]==2_000_000_000,"AMP restore")
    return dict(schedule=schedule,loss=loss,gradient_norm=diag["gradient_norm"],scale=t.scaler.get_scale(),
                components=t.last_components,coverage_pastes=pasted,resumed_epoch=t.next_epoch,resumed_batch=t.next_batch)


def benchmark(t,folder,n):
    # Each block restarts from exactly the same optimizer, EMA, RNG and next data order.
    for batch in itertools.islice(t.loader(15,1),n+3):
        for s in batch: base(t,s)
    rows=[]
    for name in ("full","partial","partial","full"):
        t.restore(folder/"latest.path")
        t.arm(folder/"amp_events.jsonl")
        loader=iter(t.loader(15,1))
        with ExitStack() as ctx:
            if name=="full":
                ctx.enter_context(patch.object(t,"batch_input",ResumeTrainer.batch_input.__get__(t)))
                ctx.enter_context(patch.object(t,"_mix_losses",E1f._mix_losses.__get__(t)))
            gpu=[]
            stop=threading.Event()
            def monitor():
                while not stop.is_set():
                    sample=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                                                    "--format=csv,noheader,nounits"],text=True)
                    gpu.append([int(v.strip()) for v in sample.strip().split(",")])
                    stop.wait(.2)
            worker=threading.Thread(target=monitor)
            try:
                for i in range(n+3):
                    if i==3: worker.start()
                    torch.cuda.synchronize()
                    wall,cpu=time.perf_counter(),time.process_time()
                    batch=next(loader)
                    loss,_,_,diag=t.update(batch)
                    torch.cuda.synchronize()
                    duration=time.perf_counter()-wall
                    if i<3:continue
                    stats=[s["stats"] for s in batch]
                    rows.append(dict(mode=name,iteration=i,seconds=duration,cpu_main_s=time.process_time()-cpu,
                            feature_s=sum(s["regeneration_seconds"] for s in stats),
                            cache_s=sum(s.get("cache_read",0) for s in stats),dirty=sum(s.get("dirty",0) for s in stats),
                            recomputed=sum(s.get("expanded",0) for s in stats),reused=sum(s.get("reused",0) for s in stats),
                            loss=loss,allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                            gpu_pct=gpu[-1][0] if gpu else None,gpu_used_mib=gpu[-1][1] if gpu else None))
            finally:
                stop.set()
                if worker.ident is not None: worker.join()
        del loader
        print(name,"mean seconds/batch",np.mean([r["seconds"] for r in rows if r["mode"]==name]),flush=True)
    report={}
    for name in ("full","partial"):
        subset=[r for r in rows if r["mode"]==name]
        report[name]={}
        for k in ("seconds","cpu_main_s","feature_s","cache_s","dirty","recomputed","reused","gpu_pct","gpu_used_mib","allocated_mib"):
            vals=[r[k] for r in subset if r[k] is not None]
            if vals: report[name][k]=dict(mean=float(np.mean(vals)),median=float(np.median(vals)))
        report[name]["estimated_train_epoch_s"]=report[name]["seconds"]["mean"]*(len(t.dataset)//3)
    clean=report["partial"]["reused"]["mean"]
    report["occupied_cache_reuse_fraction"]=clean/(clean+report["partial"]["recomputed"]["mean"])
    return dict(rows=rows,summary=report,scope="loader+raw CP+features+augmentation+forward/backward+optimizer+EMA+coverage; excludes validation/checkpoint, CPU main only")


def build_all(t):
    clock=time.monotonic()
    existing=list(t.cache.root.glob("*/*.npz"))
    previous_bytes=sum(p.stat().st_size for p in existing)
    remaining=len(t.dataset)-len(existing)
    expected=remaining*previous_bytes/max(1,len(existing))
    volumes=[RUN]+([Path("/mnt/c")] if Path("/mnt/c/Windows").is_dir() else [])
    free=lambda:min(shutil.disk_usage(vol).free for vol in volumes)
    reserve=8*2**30  # allow space for atomic checkpoints and leave room for the host
    require(free()>reserve+expected*1.2,"Insufficient host/guest space for remaining cache and checkpoints")
    print(f"Cache: verify {len(existing)} existing, build {remaining}; estimated additional {expected/2**30:.2f} GiB",flush=True)
    for i in range(len(t.dataset)):
        if i%250==0: require(free()>reserve,"Low disk space; keep completed cache entries and stop")
        base(t,t.dataset[i])
        if (i+1)%1000==0:
            print("Verified/cached",i+1,"/",len(t.dataset),flush=True)
            atomic_json(t.output/"cache_progress.json",dict(verified=i+1,total=len(t.dataset),
                        elapsed_seconds=time.monotonic()-clock,free_bytes=free()))
    files=list(t.cache.root.glob("*/*.npz"))
    require(len(files)==len(t.dataset),"Incomplete cache population")
    out=dict(scans=len(files),bytes=sum(p.stat().st_size for p in files),build_verify_seconds=time.monotonic()-clock,
             reused_scans=len(existing),reused_bytes=previous_bytes,new_scans=remaining,key=t.cache.key)
    atomic_json(t.cache.root/"complete.json",out)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batches",type=int,default=12)
    args=parser.parse_args()
    require(args.batches>=8,"At least 8 measured batches per block")
    RUN.mkdir(exist_ok=True,parents=True)
    if (RUN/"epoch0_random_init.path").exists(): raise FileExistsError("Training already started")
    folder=RUN/"checks"/time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    report=dict(status="RUNNING",directory=str(folder))
    try:
        arch,data,hashes=recipe()
        report["hashes"]=hashes
        archive=json.loads((STOP/"sha256.json").read_text())
        for p,h in archive.items(): require(sha256(STOP/p)==h,p)
        report["e1f"]=json.loads((STOP/"termination_record.json").read_text())
        report["source_audit"]="Archived E.1f files and recovered AMP source match. Legacy training caches rejected: see E.0c raw_copy_paste_integrity.json."
        report["changed"]=FILES[:-1]
        report["config_diff"]=dict(aux_decay=arch["aux_decay"],regeneration="dirty cells; global normalization",amp="recovery scale and growth interval from scratch")
        report["training_command"]=".venv/bin/python -Bu train_pointnet_e1g.py"
        report["git"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        for p in hashes:
            if Path(p).suffix in (".py",".yaml"):
                dest=RUN/"source"/p
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists() and sha256(dest)!=hashes[p]:
                    prior=folder/"prior_source"/p
                    prior.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(dest,prior)
                if not dest.exists() or sha256(dest)!=hashes[p]:
                    shutil.copyfile(p,dest)
        for fname,obj in (("training_config.yaml",arch),("dataset_config.yaml",data)):
            (RUN/fname).write_text(yaml.safe_dump(obj,sort_keys=False))
        cache_parent=RUN/"cache_generations"/folder.name
        cache_parent.mkdir(parents=True,exist_ok=False)
        report["cache_parent"]=str(cache_parent)
        t=Trainer(arch,data,folder,hashes,cache_parent=cache_parent)
        report["cache_intake"]=seed_generation(t)
        torch.cuda.synchronize()
        report["cache_spec"]=str(t.cache.root/"spec.json")
        report["equivalence"]=equivalence(t)
        print("All equivalence cases passed",flush=True)
        report["smoke"]=smoke(t,folder)
        report["benchmark"]=benchmark(t,folder,args.batches)
        atomic_json(folder/"measured.json",report)
        summary=report["benchmark"]["summary"]
        require(all(summary["partial"]["seconds"][k]<summary["full"]["seconds"][k] for k in ("mean","median")),
                "End-to-end speedup not demonstrated; do not train")
        report["cache"]=build_all(t)
        report["status"]="PASS"
    except BaseException:
        report.update(status="FAIL",error=traceback.format_exc())
        raise
    finally:
        atomic_json(folder/"report.json",report)
        atomic_json(RUN/"verification.json",report)


if __name__=="__main__":
    main()
