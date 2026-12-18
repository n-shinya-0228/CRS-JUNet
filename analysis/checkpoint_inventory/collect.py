"""Read-only inventory; no tensor storage reads (FakeTensorMode + mmap)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv
import json
import re
import zipfile
from pathlib import Path
from datetime import datetime
import torch
import yaml
from torch._subclasses.fake_tensor import FakeTensorMode

OUT = Path("analysis/checkpoint_inventory")
H = Path("analysis/rider_height_postprocess_ablation")
M = json.loads((H/"checkpoint_manifest.json").read_text())
N = ["car","bicycle","motorcycle","truck","other-vehicle","person","bicyclist","motorcyclist","road","parking","sidewalk","other-ground","building","fence","vegetation","trunk","terrain","pole","traffic-sign"]
GROUP = {"small7":[2,3,6,7,8,18,19],"cp9":[2,3,4,5,6,7,8,18,19],"cp5":[2,3,4,5,6]}
U = "unknown"
def read(p):
    try: return json.loads(p.read_text())
    except (ValueError,OSError): return {}
def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def norm(r):
    c=r.get("class_iou",r.get("per_class_iou",{}))
    if isinstance(c,list) and len(c)==19: c=dict(zip(N,c))
    if not isinstance(c,dict): c={}
    if set(N)<=c.keys():
        r.update({k:sum(float(c[N[i-1]]) for i in ids)/len(ids) for k,ids in GROUP.items()})
    r["all19"]=set(N)<=c.keys()
    r.update({n:c[n] for n in N if n in c})
    return r
def history(p):
    data=read(p/"training_history.json")
    if isinstance(data,list):
        return [norm(dict(r,miou=r.get("miou",r.get("validation_miou",r.get("stage2_miou"))))) for r in data], "training_history.json"
    if (p/"metrics.jsonl").exists():
        rows=[]
        for l in (p/"metrics.jsonl").read_text().splitlines():
            try:
                r=json.loads(l);rows.append(norm(dict(epoch=r["epoch"],**r["valid"],training_loss=r.get("train",{}).get("loss"))))
            except (ValueError,KeyError): pass
        return rows,"metrics.jsonl"
    rows=[]; epoch=None; current=None
    for f in [p/"log.txt",p/"train_log.txt"]:
        if not f.exists(): continue
        for l in f.open(errors="replace"):
            m=re.search(r"Epoch: \[(\d+)\]",l)
            if m: epoch=int(m[1])
            m=re.search(r"Validation: acc ([\d.]+) \| mIoU ([\d.]+) \| loss ([\d.]+)",l)
            if m and epoch is not None:
                current=dict(epoch=epoch,accuracy=float(m[1]),miou=float(m[2]),loss=float(m[3]),class_iou={});rows.append(current)
            m=re.search(r"IoU class (\d+) \[([^]]+)\] = ([\d.]+)",l)
            if m and current is not None and 1<=int(m[1])<=19: current["class_iou"][N[int(m[1])-1]]=float(m[3])
        if rows: return [norm(r) for r in rows],f.name+" (rounded)"
    return [],U
def metadata(p):
    st=p.stat(); r=dict(path=str(p),bytes=st.st_size,mtime=datetime.fromtimestamp(st.st_mtime).isoformat())
    if "stepE1i_" in str(p) and p.name=="latest.path":
        return dict(r,metadata="active latest: not opened")
    try:
        with FakeTensorMode():
            d=torch.load(p,map_location="cpu",mmap=True,weights_only=False)
        if not isinstance(d,dict): return dict(r,metadata=type(d).__name__)
        for key in ("epoch","next_epoch","next_batch","selection","best_val_iou","best_val_epoch","best_miou","best_epoch"):
            if isinstance(d.get(key),(str,int,float)):r[key]=d[key]
        for key,names in {"model":["model","model_train","state_dict","student"],"ema":["model_ema","ema_model","student_ema"],"optim":["optim","optimizer","optimizer_state_dict"],"scheduler":["scheduler"],"amp":["scaler"],"rng":["rng"],"coverage":["coverage"]}.items():
            r[key]=any(k in d and d[k] is not None for k in names)
        r["keys"]=";".join(map(str,d.keys()))
        r["best_summary"]=str(d.get("best",""))
        r["metadata"]="CPU fake tensors"
        if p.stat().st_mtime_ns!=st.st_mtime_ns: return dict(path=str(p),metadata="changed during read")
    except Exception as e: r["metadata"]=str(e)[:200]
    return r
def main():
    inv=[];cks=[];metrics=[];configs=[];reuse=[]
    audit=list(csv.DictReader(open("analysis/accuracy_improvement_audit/historical_experiment_comparison.csv")))
    audit_by={r["source"]:r for r in audit}
    exact=list(csv.DictReader(open("analysis/accuracy_improvement_audit/epoch_metrics.csv")))
    refs={str(Path(v["path"]).parent):k for k,v in M["checkpoints"].items()}
    off={r["model"]:r for r in csv.DictReader(open(H/"evaluation_summary.csv"))}
    roots=[Path(r) for r in ("logs","log_old","log_pointnet","hirobe","point_encoder_runs","point_encoder_tuning","point_encoder_balanced_sampling","output")]
    for root in roots:
        # Scope to experiment directories, excluding bulk dataset/cache and source trees.
        folders=[root] if root.name=="point_encoder_runs" else sorted(p for p in root.iterdir() if p.is_dir())
        for p in folders:
            files=[q for q in p.iterdir() if q.is_file()]
            checkpoints=[q for q in files if q.suffix in (".path",".pt",".pth",".ckpt")]
            kind="encoder" if root.name.startswith("point_encoder") else "junior" if root.name=="hirobe" else "output" if root.name=="output" else "diagnostic" if re.search("preflight|probe|integrity|setup_checks|sensitivity|stepE0",p.name,re.I) else "segmentation"
            if "stepD2_class" in p.name:kind="inference"
            rows,src=history(p)
            a=audit_by.get(str(p),{})
            if a:
                known=[r for r in exact if r["experiment"]==a["experiment"]]
                if known and not (p/"training_history.json").exists():
                    rows=[norm(dict(epoch=int(r["epoch"]),miou=float(r["validation_miou"]),class_iou={n:float(r[n]) for n in N},accuracy=r["validation_acc"],loss=r["validation_loss"])) for r in known];src="prior audit epoch_metrics.csv"
            height="D" if "stepE1h_" in p.name or "stepE1i_" in p.name else "A" if str(p) in refs else U
            ck=[metadata(q) for q in checkpoints]
            for q in ck: q.update(experiment=str(p),height_selection=height)
            cks.extend(ck)
            # Include nested auxiliary snapshots without reading bulk cache arrays.
            for sub in p.iterdir():
                if sub.is_dir() and (sub.name.startswith(("stop_","resume_","smoke","amp_recovery")) or "preflight" in p.name):
                    for q in sub.iterdir():
                        if q.is_file() and q.suffix in (".path",".pt",".pth",".ckpt"):
                            cks.append(dict(metadata(q),experiment=str(p),role="auxiliary snapshot"))
            config={}
            for f in ("training_config.yaml","arch_cfg.yaml","run_config.json"):
                if (p/f).exists():
                    try:config=yaml.safe_load((p/f).read_text()) or {}
                    except Exception:pass
                    break
            inv.append(dict(experiment=str(p),kind=kind,height=height,epochs=len(rows),history_source=src,
                            files=";".join(q.name for q in files),source=(p/"source").is_dir(),
                            tensorboard=(p/"tfrecord").exists() or (p/"tb_view").exists(),
                            result_status=read(p/"results.json").get("status",U)))
            for r in rows: metrics.append(dict(experiment=str(p),height=height,source=src,**r))
            configs.append(dict(experiment=str(p),height=height,**{k:a.get(k,U) for k in ("features","cp_method","cp_probability","cp_max","val")},model=config.get("model",U),train=config.get("train",U),copy_paste=config.get("copy_paste",U),cell_dropout=config.get("cell_dropout",U),full_config=config))
            row=dict(experiment=str(p),kind=kind,height=height,latest=(p/"latest.path").exists(),epochs=len(rows),all19_epochs=sum(r["all19"] for r in rows))
            for k in ("miou","small7","cp9","cp5"):
                best=max((r for r in rows if isinstance(r.get(k),(int,float))),key=lambda r:r[k],default=None)
                matching=[q["path"] for q in ck if best and q.get("epoch")==best["epoch"] and q.get("model") and not Path(q["path"]).name.startswith("epoch0")]
                row.update({k+"_best":best[k] if best else U,k+"_epoch":best["epoch"] if best else U,k+"_checkpoint":";".join(matching),k+"_status":"A" if matching else "E" if not best or any("epoch" not in q for q in ck if "best" in q["path"]) else "D" if not ck else "C" if any("best" in q["path"] for q in ck) else "B"})
            row.update(off_evaluated=off.get(refs.get(str(p)),{}).get("D",U),off_possible="candidate" if ck and kind=="segmentation" else U,official_point="unverified",resume="candidate" if any(q.get("optim") and q.get("scheduler") for q in ck) else U)
            reuse.append(row)
            print(p,len(rows),flush=True)
    for n,r in [("experiment_inventory",inv),("checkpoint_inventory",cks),("metric_history_inventory",metrics),("experiment_config_comparison",configs),("thesis_reusability",reuse)]: write(n,r)
    print("counts",len(inv),len(cks),len(metrics))
if __name__=="__main__": main()
