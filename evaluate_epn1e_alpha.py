"""Read-only, gated alpha inference on E-PN.1e's best EMA; no train or encoder path."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from loguru import logger
import numpy as np
import torch
from torch.utils.data import SequentialSampler
import yaml

from eval_c2_pointnetonly_soft import build_alpha_maps
from evaluate_c2_pnonly_classalpha import (
    ALPHA_TABLE, CLASS_NAMES, MODES, Observed, SMALL_CLASSES, Trainer,
    alpha_map, digest, final_pred, iouEval, load_best, save,
)

RUN = Path("logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2")
OUT = Path("output/E_PN1e_alpha_ablation")
OLD = Path("logs/SJNet3_C2_PointNetOnly_ClassAlpha_Eval")
CP5 = [2,3,4,5,6]
CP9 = [*CP5,7,8,18,19]
EXPECTED = dict(miou=48.9196,accuracy=86.5385,small_miou=35.7819,cp5_miou=38.3656,cp9_miou=36.6511)
EDGES = np.linspace(.59,1.61,52)


def file_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def protected(ds):
    paths = [p for folder in (RUN,OLD) for p in folder.rglob("*") if p.is_file()]
    paths += [Path(p) for p in ds.scan_files]+[Path(ds.get_pointnet_file(p)) for p in ds.scan_files]
    paths += [Path(p) for p in ("lib/models/SJNet3_C2_PointNetOnly.py","lib/trainer/trainer_C2_PointNetOnly.py",
            "lib/dataset/SemanticKitti_PointNetOnly.py","lib/trainer/trainer_C2_PNOnly_Paper9.py",
            "evaluate_c2_pnonly_classalpha.py","eval_c2_pointnetonly_soft.py","lib/utils/ioueval.py")]
    h = hashlib.sha256()
    for p in sorted(paths):
        st = p.stat()
        h.update(f"{p}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return dict(files=len(paths),path_size_mtime_sha256=h.hexdigest())


def tensor_input(batch,device):
    x = torch.cat((batch[0],batch[1]),1).to(device)
    if x.shape[1:]!=(17,512,512) or x.dtype!=torch.float32 or batch[14].any():
        raise ValueError("Unexpected input or paste")
    return x


def infer(model,x,mode):
    if mode==MODES[0]:
        return model(x)["logits"],None,None
    raw = model.inference_alpha(x,1.2)["logits"]
    if mode==MODES[1]:
        return raw,None,None
    a = alpha_map(raw,x[:,16:17],mode=="Hard")
    return model.inference_alpha(x,a)["logits"],raw,a


def smoke(model,batch,device):
    def outputs(items):
        x = tensor_input(items,device)
        result = {}
        for m in MODES:
            logits,raw,a = infer(model,x,m)
            if logits.dtype!=torch.float32 or not logits.isfinite().all():
                raise ValueError("Invalid logits")
            if m==MODES[0]:
                torch.testing.assert_close(logits,model.inference_alpha(x,1.)["logits"],rtol=0,atol=0)
            if m==MODES[1]:
                fixed = torch.full_like(x[:,16:17],1.2)
                torch.testing.assert_close(logits,model.inference_alpha(x,fixed)["logits"],rtol=0,atol=0)
            if a is not None:
                expected = build_alpha_maps(raw,x[:,16:17])[int(m=="Soft")]
                torch.testing.assert_close(a,expected,rtol=0,atol=0)
                if (a.shape!=x[:,16:17].shape or not a.isfinite().all() or a.min()<.6-1e-6
                        or a.max()>1.6+1e-6 or (a[x[:,16:17]==0]!=1.2).any()):
                    raise ValueError("Invalid alpha map")
            result[m] = (final_pred(logits,items[8].to(device)).cpu(),None if a is None else a.cpu())
        return result
    first = outputs(batch)
    changed = list(batch)
    changed[2] = (changed[2]+1)%20
    second = outputs(changed)
    for m in MODES:
        for a,b in zip(first[m],second[m]):
            if a is not None:
                torch.testing.assert_close(a,b,rtol=0,atol=0)
    # Warm up the singleton tail too, before the first measured forward.
    x = tensor_input(batch,device)[:1]
    for mode in MODES:
        infer(model,x,mode)
    torch.cuda.synchronize()
    return dict(status="PASS",modes=MODES,input_shape=list(batch[0].shape[:1])+[17,512,512],
                corrupted_gt_invariant=True,normal_forward_equals_alpha1=True,constant_map_equals_global12=True,
                map_matches_lab=True,unobserved_alpha=1.2,warmup_batch_sizes=[2,1])


def score(e):
    miou,cls = e.getIoU()
    return dict(miou=miou.item(),accuracy=e.getacc().item(),class_iou=cls.tolist(),
                small_miou=cls[SMALL_CLASSES].mean().item(),cp5_miou=cls[CP5].mean().item(),
                cp9_miou=cls[CP9].mean().item(),pred_by_gt=e.conf_matrix.tolist())


def phase(t,loader,mode,obs):
    ev = iouEval(20,t.device,[0])
    raw_ev = iouEval(20,t.device,[0]) if mode==MODES[1] else None
    manifest,stage1_hash = hashlib.sha256(),hashlib.sha256()
    hist = np.zeros(len(EDGES)-1,np.int64)
    n = 0
    seconds = 0.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for batch in loader:
        ids = [f"{s}/{f}" for s,f in zip(batch[4],batch[5])]
        if ids!=[f"08/{i:06d}.label" for i in range(n,n+len(ids))]:
            raise ValueError(f"Unmatched frame ids: {ids}")
        manifest.update(("\n".join(ids)+"\n").encode())
        x = tensor_input(batch,t.device)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        logits,raw,a = infer(t.model,x,mode)
        torch.cuda.synchronize()
        seconds += time.perf_counter()-tic
        if not logits.isfinite().all():
            raise ValueError(f"Nonfinite logits: {mode} {ids}")
        # Labels enter only after both forwards.
        y = batch[2].to(t.device)
        ev.addBatch(final_pred(logits,batch[8].to(t.device)),y)
        if mode!=MODES[0]:
            raw_pred = (raw if raw is not None else logits).argmax(1)
            mask = batch[1][:,0].numpy().astype(bool)
            gt = batch[2].numpy()[mask]
            pred = raw_pred.cpu().numpy()[mask]
            stage1_hash.update(pred.astype(np.uint8).tobytes())
            if raw_ev is not None:
                raw_ev.addBatch(raw_pred,y)
                obs.add_stage1(gt,pred)
            else:
                values = a[:,0].cpu().numpy()[mask]
                h = np.histogram(values,bins=EDGES)[0]
                if h.sum()!=len(values):
                    raise ValueError("Invalid observed alpha range")
                hist += h
                obs.add_map(mode,gt,pred,values)
        n += len(ids)
        if n%512==0:
            logger.info("{} {}/4071",mode,n)
        del logits,raw,a,x,y
    torch.cuda.synchronize()
    if n!=4071 or int(ev.conf_matrix.sum())!=n*512**2:
        raise ValueError("Incomplete validation")
    return dict(**score(ev),frames=n,frame_sha256=manifest.hexdigest(),raw_stage1_observed_sha256=stage1_hash.hexdigest(),
                raw_stage1=None if raw_ev is None else score(raw_ev),histogram=hist.tolist(),
                seconds_per_scan=seconds/n,forward_seconds=seconds,validation_wall_s=time.perf_counter()-started,
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",default="SemanticKitti")
    args = cli.parse_args()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("One CUDA device required")
    OUT.mkdir(parents=True,exist_ok=False)
    logger.add(OUT/"evaluation.log")
    save(OUT/"command.json",dict(argv=sys.argv,cwd=str(Path.cwd()),executable=sys.executable))
    ckpt = RUN/"best_val.path"
    arch,data = [yaml.safe_load((RUN/f).read_text()) for f in ("arch_cfg.yaml","data_cfg.yaml")]
    s = load_best(ckpt,arch,data)
    refs = [json.loads(line) for line in (RUN/"validation_metrics.jsonl").read_text().splitlines()]
    ref = max(refs,key=lambda r:r["miou"])
    ema = digest(s["model_ema"])
    if (ref["epoch"]!=12 or s["epoch"]!=12 or s["best_val_iou"]!=ref["miou"] or ema!=digest(s["model"])
            or any(abs(100*ref[k]-v)>.000051 for k,v in EXPECTED.items())):
        raise ValueError("Unexpected run, best epoch, reference or EMA")
    ck_hash = file_hash(ckpt)
    torch.set_num_threads(4)
    t = Trainer(arch,data,args.dataset,str(OUT),logger,evaluation_only=True)
    try:
        t.model.load_state_dict(s["model_ema"],strict=True)
        del s
        t.model.eval().requires_grad_(False)
        t.current_epoch = ref["epoch"]
        loader = t.parser.get_valid_set()
        if (len(loader.dataset)!=4071 or t.parser.valid_sequences!=[8] or loader.dataset.is_train
                or loader.dataset.copy_paste_prob or loader.batch_size!=2 or loader.drop_last
                or not isinstance(loader.sampler,SequentialSampler) or hasattr(t,"optimizer")
                or tuple(t.parser.get_xentropy_class_string(i) for i in range(20))!=CLASS_NAMES
                or [i for i,b in data["learning_ignore"].items() if b]!=[0]):
            raise ValueError("Invalid evaluation pipeline")
        pre = protected(loader.dataset)
        meta = dict(checkpoint=str(ckpt),file_sha256=ck_hash,ema_sha256=ema,epoch=12,selected="model_ema",
                    precision="FP32 (validator backend settings)",amp=False,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    protected_before=pre)
        if digest(t.model.state_dict())!=ema:
            raise ValueError("EMA load failed")
        sm = smoke(t.model,next(iter(loader)),t.device)
        if digest(t.model.state_dict())!=ema:
            raise ValueError("Smoke modified weights")
        save(OUT/"smoke.json",dict(**sm,**meta))
        obs = Observed()
        modes = {}
        for m in MODES:
            logger.info("Starting {}, independent synchronized timing",m)
            r = modes[m] = phase(t,loader,m,obs)
            save(OUT/(m+".json"),r)
            logger.info("{} mIoU={:.6f}% wall={:.1f}s",m,r["miou"]*100,r["validation_wall_s"])
            if m==MODES[0]:
                delta = {k:100*(r[k]-ref[k]) for k in EXPECTED}
                ok = abs(delta["miou"])<=.01
                save(OUT/"baseline_gate.json",dict(passed=ok,miou_tolerance_pp=.01,delta_pp=delta,reference=ref))
                if not ok:
                    raise RuntimeError(f"Global1.0 baseline gate failed: {delta}")
            elif r["frame_sha256"]!=modes[MODES[0]]["frame_sha256"] or (
                    r["raw_stage1_observed_sha256"]!=modes[MODES[1]]["raw_stage1_observed_sha256"]):
                raise RuntimeError("Unmatched frames or Stage1 predictions")
        meta.update(protected_after=protected(loader.dataset),after_ema_sha256=digest(t.model.state_dict()),
                    after_file_sha256=file_hash(ckpt))
        if (meta["protected_after"]!=pre or meta["after_ema_sha256"]!=ema or meta["after_file_sha256"]!=ck_hash):
            raise RuntimeError("Source/cache/checkpoint or model changed")
        save(OUT/"analysis_results.json",dict(meta=meta,reference=ref,delta_pp=delta,modes=modes,
                    alpha_table=ALPHA_TABLE,observed=obs.result(),histogram_edges=EDGES.tolist()))
        from report_epn1e_alpha import render
        render(OUT)
    finally:
        t.writer.close()


if __name__=="__main__":
    main()
