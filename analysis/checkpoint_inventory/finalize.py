"""Supplement inventory using already saved evaluation results."""
import csv,json
from pathlib import Path
from collect import OUT,H,M,read,write,norm,metadata
def readcsv(n): return list(csv.DictReader((OUT/(n+".csv")).open()))
r=readcsv("thesis_reusability")
c=readcsv("checkpoint_inventory")
m=readcsv("metric_history_inventory")
e=readcsv("experiment_inventory")
cfg=readcsv("experiment_config_comparison")
off={x["model"]:x for x in csv.DictReader(open(H/"evaluation_summary.csv"))}
for x in r:
    p=x["experiment"]
    x["off_at_saved_miou_pct"]=x.pop("off_evaluated")
    if x["height"]=="D":
        x["off_at_saved_miou_pct"]=100*float(x["miou_best"])
    x["retrain_for_best_small7"]="not needed for historical condition" if x["small7_status"]=="A" else "needed if exact missing epoch required; existing checkpoints can still be compared"
    if "stepD5_" in p:
        rows=[]
        for f in sorted(Path(p).glob("validation_epoch_*.json")):
            d=read(f)
            if d.get("scans")==4071 and "stage2" in d: rows.append(norm(dict(epoch=d["epoch"],**d["stage2"])))
        for k in ("small7","cp9","cp5"):
            b=max(rows,key=lambda y:y[k])
            match=[q["path"] for q in c if q["experiment"]==p and q.get("epoch")==str(b["epoch"]) and q.get("model")=="True" and "epoch0" not in q["path"]]
            x.update({k+"_best":b[k],k+"_epoch":b["epoch"],k+"_checkpoint":";".join(match),k+"_status":"A" if match else "C"})
        x["all19_epochs"]=len(rows)
        m.extend(dict(experiment=p,height=x["height"],source="validation_epoch JSON stage2",**y) for y in rows)
    if "stepD2_class_fixed_alpha" in p:
        x["off_at_saved_miou_pct"]=str({k:off[k]["D"] for k in ("D2_Hard","D2_Soft")})
        x["shared_checkpoint"]=M["checkpoints"]["C.2"]["path"]
        x["height"]="A (original); D (saved reevaluation)"
    if "stepE1i_" in p: x["snapshot"]="11 completed epochs; active latest not opened"
for p in Path("point_encoder_tuning").glob("*/*"):
    if p.is_dir() and list(p.glob("*.pth")):
        e.append(dict(experiment=str(p),kind="encoder",files=";".join(q.name for q in p.iterdir() if q.is_file()),history_source="epoch_results.jsonl / summary.json"))
        for q in p.glob("*.pth"): c.append(dict(metadata(q),experiment=str(p)))
for n,rows in [("thesis_reusability",r),("checkpoint_inventory",c),("metric_history_inventory",m),("experiment_inventory",e)]:write(n,rows)
