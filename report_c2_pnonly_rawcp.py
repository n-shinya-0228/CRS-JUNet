"""Update the matched comparison from completed native, Global-1.0 best checkpoints."""
import csv
import json
from pathlib import Path

import torch

from train_c2_pnonly_rawcp import BASE, PRE, RUNS, config

FOCUS = ("bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
         "motorcyclist", "pole", "traffic-sign")


def row(method, directory, arm=None):
    r = dict(method=method, HC7="NO", PN16="YES", status="not_started", best_epoch=None,
             best_miou_pct=None, small_miou_pct=None, **dict.fromkeys(FOCUS))
    if not directory.exists():
        return r
    r["status"] = "incomplete"
    if not (directory/"log.txt").exists() or "Finished Training" not in (directory/"log.txt").read_text():
        return r
    ck = torch.load(directory/"best_val.path",map_location="cpu",weights_only=True,mmap=True)
    if arm is not None and ck["arch_cfg"] != config(arm)[0]:
        raise ValueError(f"Wrong arm in {directory}")
    epoch = ck["best_val_epoch"]
    metrics = [json.loads(v) for v in (directory/"validation_metrics.jsonl").read_text().splitlines()]
    m, = [v for v in metrics if v["epoch"]==epoch]
    if ck["epoch"]!=epoch or abs(m["miou"]-ck["best_val_iou"])>1e-12:
        raise ValueError(f"Best epoch mismatch in {directory}")
    return dict(r,status="complete",best_epoch=epoch,best_miou_pct=m["miou"]*100,
                small_miou_pct=m["small_miou"]*100,**{k:100*m["class_iou"][k] for k in FOCUS})


def main():
    rows=[row("Cached CP OFF", BASE), row("Raw CP OFF", RUNS["cp0"], "cp0"),
          row("Basic Raw CP x3", RUNS["cp3"], "cp3")]
    if all(r["status"]=="complete" for r in rows[1:]):
        rows.append(dict(rows[2], method="Raw ON minus Raw OFF (pp)", best_epoch=None,
                         **{k:rows[2][k]-rows[1][k] for k in ("best_miou_pct","small_miou_pct",*FOCUS)}))
    with (PRE/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(*(f"{r['method']}: {r['status']}, mIoU %={r['best_miou_pct']}" for r in rows),sep="\n")


if __name__=="__main__":
    main()
