import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import statistics
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from audit_common import *

def legacy(d):
    train = re.compile(r"Lr: ([\de.E+-]+) \| Epoch: \[(\d+)\]")
    val = re.compile(r"Validation: acc ([.\d]+) \| mIoU ([.\d]+) \| loss ([.\d]+)")
    cls = re.compile(r"IoU class (\d+) \[[^]]+\] = ([.\d]+)")
    data = {}; ep = None
    for line in (d/"log.txt").open():
        m = train.search(line)
        if m: ep=int(m[2]); data.setdefault(ep,{})["lr"]=float(m[1])
        m = val.search(line)
        if m and ep is not None: data[ep].update(accuracy=float(m[1]),miou=float(m[2]),loss=float(m[3]),class_iou={})
        m = cls.search(line)
        if m and ep is not None and "class_iou" in data.get(ep,{}) and int(m[1]):
            data[ep]["class_iou"][NAMES[int(m[1])]]=float(m[2])
    if (d/"tfrecord").exists():
        ev=EventAccumulator(str(d/"tfrecord"),size_guidance={"scalars":0}).Reload()
        for tag,key in {"training/mIoU":"training_iou","training/loss":"training_loss","training/acc":"training_acc","validating/mIoU":"miou","validating/loss":"loss","validating/acc":"accuracy","training/lr":"lr"}.items():
            if tag in ev.Tags()["scalars"]:
                for pt in ev.Scalars(tag):
                    if "class_iou" in data.get(pt.step,{}): data[pt.step][key]=pt.value
    return [dict(epoch=int(e),**r) for e,r in sorted(data.items()) if len(r.get("class_iou",{}))==19]

def main():
    epochs=[]; summary=[]; series=[]
    for k,d in RUNS.items():
        hist = legacy(d) if k=="8ch" else js(d/"training_history.json")
        cfg=yaml.safe_load((d/("arch_cfg.yaml" if k=="8ch" else "training_config.yaml")).read_text())
        t=cfg["train"]; cp=cfg.get("copy_paste",{}); best=max(hist,key=lambda x:x["miou"]); end=hist[-1]
        summary.append(dict(experiment=k,source=str(d.relative_to(ROOT)),epochs_recorded=len(hist),best_epoch=best["epoch"],best_miou=best["miou"],best_acc=best["accuracy"],**groups(best["class_iou"]),last_epoch=end["epoch"],last_miou=end["miou"],best_minus_last_pp=100*(best["miou"]-end["miou"]),model=cfg["model"]["name"],features="7+mask" if k=="8ch" else "7+16(frozen)+mask",opt="AdamW",lr_peak=t["lr"],lr_min=t["min_lr"],warmup=t["wup_epochs"],cos=t["cos_epochs"],max_epochs=t["max_epochs"],batch=t["batch_size"],wd=t["w_decay"],net_drop=cfg["model"]["dropout"],cell_drop="scan .5 x cell .1; retain GT",cp_probability=(.75 if k=="8ch" else cp["probability"]*cp["enabled"]),cp_max=(3 if k=="8ch" else cp["max_objects_per_scan"]*cp["enabled"]),cp_method={"8ch":"BEV patch","E1a":"OFF","E1b":"3D advanced","E1c":"Raw Basic5","E1d":"paper5 random","E1e":"paper9 guided","E1f":"paper9 guided","E1g":"paper9 guided partial"}[k],aux_decay="10:25" if k=="E1g" else "50:60",early_stop=str(t.get("early_stopping","none")),class_weight="min(20,1/(normalized content +.01)); ID0=0",ema=.99,amp="train BF16; validation FP32",grad_clip=5,val="seq08; 19-class BEV; no KNN",**best["class_iou"]))
        for r in hist:
            row=dict(experiment=k,epoch=r["epoch"],lr=r["lr"],validation_miou=r["miou"],validation_acc=r["accuracy"],validation_loss=r["loss"],**groups(r["class_iou"]),**r["class_iou"])
            for f in ("training_loss","training_acc","training_iou","training_final_miou","training_final_acc","epoch_seconds"):row[f]=r.get(f)
            for f in ("training_components","validation_components","loss_weights","training_class_iou","training_group_scores"):
                row.update({f+"_"+n:v for n,v in r.get(f,{}).items()})
            epochs.append(row)
    table("historical_experiment_comparison.csv",summary)
    table("epoch_metrics.csv",epochs)
    for d in sorted((ROOT/"log_pointnet").glob("*stepC*")):
        if "before_resume" in d.name or not (d/"log.txt").exists():continue
        h=legacy(d)
        if not h: continue
        r=max(h,key=lambda x:x["miou"]); cfg=yaml.safe_load((d/"arch_cfg.yaml").read_text())
        if (d/"best_summary.json").exists():
            saved=js(d/"best_summary.json")
            if saved["epoch"]==r["epoch"]:r=dict(r,class_iou={n:saved["class_iou"][n] for n in NAMES[1:]})
        series.append(dict(run=d.name,variant="best observed",epoch=r["epoch"],epochs=len(h),miou=r["miou"],acc=r["accuracy"],lr_peak=cfg["train"]["lr"],max_epochs=cfg["train"]["max_epochs"],batch=cfg["train"]["batch_size"],**groups(r["class_iou"]),**r["class_iou"]))
    for d in sorted((ROOT/"log_pointnet").glob("*stepD*")):
        if (d/"results.csv").exists():
            rr=list(rows(d/"per_class_iou.csv"))
            for row in rows(d/"results.csv"):
                var=row.get("mode") or ("alpha_"+format(float(row["alpha"]),"g"))
                if var not in rr[0]: continue
                per={r["Class"]:float(r[var]) for r in rr if r["Class"] in NAMES[1:]}
                series.append(dict(run=d.name,variant=var,miou=float(row["miou"]),acc=float(row["accuracy"]),**groups(per),**per))
        for file in ["best_ema_soft.json","best_validation.json"]:
            if not (d/file).exists():continue
            b=js(d/file); it=b.get("stage2",b)
            ep=b.get("epoch") if "epoch" in b else js(d/"results.json")["best_epoch"]
            per=it["per_class_iou"];series.append(dict(run=d.name,variant=file,epoch=ep,miou=it["miou"],acc=it["accuracy"],**groups(per),**per))
    table("pointnet_lineage.csv",series)
if __name__=="__main__":main()

