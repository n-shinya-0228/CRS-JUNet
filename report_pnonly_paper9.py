"""Compare best *epochs*, not separately cherry-picked per-class peaks."""
import argparse
import json
from pathlib import Path

LOGS = Path("logs")
OFF = LOGS/"SJNet3_C2_PNOnly_RawCP0_bs2"
BASIC = LOGS/"SJNet3_C2_PNOnly_RawCP_Basic3_bs2"
PAPER = LOGS/"SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2"
LAB = LOGS/"SJNet3_PointNet_stepE1e_raw_cp_paper3_9class"/"training_history.json"
# Transcribed from the user's 2026-11-23 formal lab log, not the git defaults.
LAB_BEST = dict(epoch=14,miou=.508204093,accuracy=.880606,loss=.9413,class_iou={
    "car":.850585,"bicycle":.314670,"motorcycle":.424271,"truck":.663276,"other-vehicle":.325215,
    "person":.471807,"bicyclist":.504398,"motorcyclist":.052357,"road":.924223,"parking":.427296,
    "sidewalk":.785137,"other-ground":.010346,"building":.826252,"fence":.268725,"vegetation":.778618,
    "trunk":.419403,"terrain":.759626,"pole":.437035,"traffic-sign":.412637})
ADDED = ("bicyclist","motorcyclist","pole","traffic-sign")
FIVE = ("bicycle","motorcycle","truck","other-vehicle","person")
SMALL = ("bicycle","motorcycle","person",*ADDED)
NINE = (*FIVE,*ADDED)


def metrics(row):
    ious = row["class_iou"]
    return {**row,**ious,**{k:row.get(k,sum(ious[c] for c in classes)/len(classes))
            for k,classes in (("small_miou",SMALL),("cp5_miou",FIVE),("cp9_miou",NINE))}}


def rows(folder):
    path = folder/"validation_metrics.jsonl"
    return [metrics(json.loads(line)) for line in path.read_text().splitlines()] if path.exists() else []


def render(home,lab):
    text = ["# E-PN.1e comparison","",
            "Home: validation_metrics.jsonl. Hybrid: " + ("training_history.json." if lab else
            "user-confirmed formal log, overall-best epoch 14 (stop epoch 30); best-small epoch unavailable."),
            "IoU/accuracy in percent; loss is unscaled. Epoch numbering follows the source logs.",""]
    overall = []
    for key,title in (("miou","Overall-best epoch"),("small_miou","Small-best epoch")):
        chosen = [max(rr,key=lambda row:row[key]) if rr else None for rr in home]
        chosen.append(max(lab,key=lambda row:row[key]) if lab else metrics(LAB_BEST) if key=="miou" else None)
        if key=="miou":
            overall = chosen
        text.extend(["## "+title,"","| Metric | PN OFF | PN Basic 5 | PN Paper 9 | Hybrid E.1e |",
                     "|---|---:|---:|---:|---:|"])
        for k in ("epoch","miou","accuracy","loss","small_miou","cp5_miou","cp9_miou",*LAB_BEST["class_iou"]):
            values = ["n/a" if r is None else str(r[k]) if k=="epoch" else
                      f"{r[k]:.6f}" if k=="loss" else f"{100*r[k]:.4f}" for r in chosen]
            text.append("| "+" | ".join([k,*values])+" |")
        text.append("")
    if overall[2]:
        text += ["## Added classes at overall-best epochs","",
                 "| Class | PN9 minus PN5 (pp) | PN9 minus OFF (pp) | PN9 minus Hybrid9 (pp) |",
                 "|---|---:|---:|---:|"]
        for c in ADDED:
            text.append("| "+" | ".join([c,*[f"{100*(overall[2][c]-overall[j][c]):+.4f}" for j in (1,0,3)]])+" |")
    text.extend(["","Basic5 to Paper9 changes both target classes and placement/visibility policy. "
                 "Do not attribute deltas solely to class count. Hybrid and PNOnly also differ in batch size "
                 "and architecture; a single run cannot isolate feature causality."])
    return "\n".join(text)+"\n"


def report_comparison(directory=PAPER,lab_history=LAB,*,output=None):
    lab = [metrics(r) for r in json.loads(lab_history.read_text())] if lab_history.is_file() else []
    result = render([rows(p) for p in (OFF,BASIC,directory)],lab)
    if output is None:
        output = directory/"comparison.md"
    with output.open("x") as f:
        f.write(result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-history",type=Path,default=LAB)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    report_comparison(lab_history=args.lab_history,output=args.output)
