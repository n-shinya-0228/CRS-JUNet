"""Render E-PN.1f curves and compare whole epochs (never individual class maxima)."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from report_pnonly_paper9 import PAPER, FIVE, NINE, SMALL

RUN = PAPER.with_name("SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1f_bs2")


def plot(path,x,series,label):
    fig = Figure(figsize=(9,5),layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for key,values in series.items():
        ax.plot(x[:len(values)],values,label=key)
    ax.set(xlabel="Epoch (zero-based)",ylabel=label)
    ax.legend(ncol=3,fontsize=8)
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp,format="png",dpi=130)
    tmp.replace(path)


def coverage_plot(folder,history):
    groups = history[0]["coverage"]
    plot(folder/"donor_coverage_curve.png",[r["epoch"] for r in history],
         {str(c):[r["coverage"][c]["cum_coverage_pct"] for r in history] for c in groups},
         "Cumulative successful donor coverage (%)")


def metrics(row):
    cls = row["class_iou"]
    return {**row,**{k:row.get(k,sum(cls[n] for n in names)/len(names))
                     for k,names in (("small_miou",SMALL),("cp5_miou",FIVE),("cp9_miou",NINE))}}


def selections(rows):
    return [max(rows,key=lambda v:v[k]) if rows else None for k in ("miou","small_miou","cp9_miou")]+[
            next((v for v in rows if v["epoch"]==99),None)]


def render(folder=RUN,hybrid=None):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import csv
    old = [metrics(json.loads(line)) for line in (PAPER/"validation_metrics.jsonl").read_text().splitlines()]
    hist = json.loads((folder/"training_history.json").read_text())
    new = [metrics(h["valid"]) for h in hist]
    lab = [metrics(r) for r in json.loads(Path(hybrid).read_text())] if hybrid else []
    selected = list(zip(selections(old),selections(new),selections(lab)))
    names = [n for n in old[0]["class_iou"] if n!="unlabeled"]
    lines = ["# E-PN.1f comparison","",f"Completed {len(new)}/100 epochs; "
             "Hybrid E.1f: "+("supplied epoch history." if lab else "not available, not imputed."),""]
    for title,rows in zip(("Overall best","Small best","CP9 best","Epoch 99"),selected):
        lines += ["## "+title,"","| Metric | E-PN.1e | E-PN.1f | Hybrid E.1f |","|---|---:|---:|---:|"]
        for k in ("epoch","miou","accuracy","small_miou","cp5_miou","cp9_miou",*names):
            values = ["n/a" if r is None else str(r["epoch"]) if k=="epoch" else
                      f"{100*(r[k] if k in r else r['class_iou'][k]):.4f}" for r in rows]
            lines.append("| "+" | ".join([k,*values])+" |")
        lines.append("")
    oldtb = EventAccumulator(str(PAPER/"tfrecord")).Reload()
    train_old = {k:{e.step:e.value for e in oldtb.Scalars(tag)} for k,tag in
                 (("loss","training/loss"),("miou","training/mIoU"),("accuracy","training/acc"))}
    old_by_epoch = {r["epoch"]:r for r in old}
    common = []
    for h in hist:
        e = h["epoch"]
        if e>=31 or e not in old_by_epoch:
            continue
        row = {"epoch":e}
        for k in ("loss","miou","accuracy","small_miou","cp5_miou","cp9_miou"):
            for prefix,r in (("e1e",old_by_epoch[e]),("e1f",h["valid"])):
                row[prefix+"_val_"+k] = r[k]
        for k in train_old:
            row["e1e_train_"+k] = train_old[k][e]
            row["e1f_train_"+k] = h["train"][k]
        common.append(row)
    with (folder/"common_first31.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=common[0])
        w.writeheader()
        w.writerows(common)
    for k in ("loss","miou","small_miou"):
        series = {"E1f val":[h["valid"][k] for h in hist],"E1e val":[r[k] for r in old]}
        if k in train_old:
            series.update({"E1f train":[h["train"][k] for h in hist],"E1e train":[train_old[k][i] for i in sorted(train_old[k])]})
        plot(folder/(k+"_curve.png"),list(range(max(len(old),len(hist)))),series,k)
    plot(folder/"classwise_iou_curve.png",list(range(len(hist))),{n:[r["class_iou"][n] for r in new] for n in names},"IoU")
    lines += [f"Common first {len(common)} epochs: common_first31.csv. Metrics in tables are percentages.",
              "LR, regularization and training duration are evaluated as a bundle; no single-factor causal claim."]
    (folder/"E_PN1F_REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--hybrid-history",type=Path)
    args = cli.parse_args()
    render(hybrid=args.hybrid_history)
