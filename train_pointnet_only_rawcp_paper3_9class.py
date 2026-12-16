"""Scratch E-PN.1e. Formal training requires the matched home/lab real-data smoke."""
import argparse
import json
import os
from itertools import islice
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml
from loguru import logger

from preflight_pnonly_paper9 import DB, LAB_SHA, NEW_MANIFEST, OVERLAY, PRE, RUN, recipe, split
from train_c2_pnonly_rawcp import PRE as OLD_PRE, RUNS, signature, verify_gate, write
from train_pointnet_c2_pnonly import iouEval
from trainer_C2_PNOnly_Paper9 import PaperTrainer
from trainer_C2_PNOnly_RawCP import digest
from lib.utils.pnonly_rawcp import regenerate, sha256, encoder_precision
from lib.utils.raw_point_copy_paste_e1e import CLASSES
from lib.utils.raw_point_copy_paste_paper_e1d import grid
from lib.utils.raw_point_copy_paste_e0b import deterministic_labels

EXPECTED = {2:2034,3:1510,4:1241,5:3607,6:2882,7:647,8:286,18:2597,19:411}
LAB_FILES = [OVERLAY,Path(yaml.safe_load(OVERLAY.read_text())["base"]),Path("build_donors_e1e.py"),
             Path("lib/dataset/SemanticKitti_PointNet_RawCopyPaste_E1.py"),
             *(Path("lib/utils")/(s+".py") for s in ("raw_point_copy_paste_e1e","raw_point_copy_paste_paper_e1d",
                 "raw_point_copy_paste_basic_e1c","raw_point_copy_paste_e0b","raw_point_copy_paste_e0c","laserscan_Pointnet"))]
HOME_FILES = [Path(__file__),Path("preflight_pnonly_paper9.py"),Path("lib/trainer/trainer_C2_PNOnly_Paper9.py")]


def protected():
    return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for folder in RUNS.values()
            for p in folder.rglob("*") if p.is_file()}


def pins(root):
    for p in LAB_FILES:
        actual = subprocess.check_output(["git","hash-object",p],text=True).strip()
        if actual != subprocess.check_output(["git","rev-parse",f"{LAB_SHA}:{p}"],text=True).strip():
            raise ValueError(f"Differs from lab Git: {p}")
    cal = json.loads((PRE/"calibration.json").read_text())
    if (cal["selected"]!=24 or cal["lab_commit"]!=LAB_SHA or cal["dataset"]!=str(Path(root).resolve())
            or {int(c):n for c,n in cal["inventory"]["groups"].items()}!=EXPECTED
            or sha256(DB/"manifest.json")!=NEW_MANIFEST):
        raise ValueError("Lab's recorded budget, donor counts or dataset differ")
    return dict(home=signature(root),code={p.name:sha256(p) for p in HOME_FILES},
                calibration=sha256(PRE/"calibration.json"),lab=LAB_SHA,new_manifest=NEW_MANIFEST)


def smoke(t):
    mapping = t.DATA["learning_map"]
    before = digest(t.encoder)
    _,held = split(t.raw.files)
    examples = {}
    for idx in held:
        s = t.raw[idx]
        pts,packed = s["points"],s["packed"]
        t.prepare(s)
        objects = s["placement"] or []
        if len(objects)>3 or len(s["points"])!=len(s["packed"]) or len(pts)!=len(packed):
            raise ValueError("Raw cloud/label/object count")
        if not objects:
            continue
        take = s["paste_points"]
        np.testing.assert_array_equal(s["points"][~take],pts)
        np.testing.assert_array_equal(s["packed"][~take],packed)
        ids = s["packed"] >> 16
        synth = {p["synthetic_instance_id"] for p in objects}
        if len(synth)!=len(objects) or synth & set(ids[~take]) or set(ids[take])!=synth:
            raise ValueError("Invalid pasted instance IDs")
        for p in objects:
            cid = p["learning_id"]
            obj = ids==p["synthetic_instance_id"]
            if (cid not in CLASSES or obj.sum()!=p["added_points"] or
                    {mapping[int(v)] for v in np.unique(s["packed"][obj]&65535)}!={cid}):
                raise ValueError("Invalid pasted semantic labels")
        if any(p["learning_id"] not in examples for p in objects):
            x,m,y,h,paste = regenerate(s,t.encoder,mapping)
            clean = regenerate(dict(s,points=pts,packed=packed,paste_points=None),t.encoder,mapping)[0]
            with encoder_precision():
                cells,inv,valid = grid(s["points"],t.device)
            np.testing.assert_array_equal(np.flatnonzero(m.numpy()),cells)
            np.testing.assert_array_equal(np.flatnonzero(paste.numpy()),np.unique(cells[inv[take[valid]]]))
            torch.testing.assert_close(y,deterministic_labels(cells,inv,s["packed"][valid],mapping))
            if (not paste.any() or (paste>m).any() or x[:,~m[0].bool()].any() or
                    torch.equal(x[:,paste[0].bool()],clean[:,paste[0].bool()]) or
                    not torch.isfinite(x).all() or not torch.isfinite(h).all()):
                raise ValueError("Feature/mask registration failure")
            for p in objects:
                examples.setdefault(p["learning_id"],dict(scan=s["scan_id"],donor=p["donor_id"]))
        if set(examples)==set(CLASSES):
            break
    if set(examples)!=set(CLASSES):
        raise ValueError(f"Missing pasted classes: {set(CLASSES)-set(examples)}")
    ev = iouEval(20,t.device,[0])
    t.train_epoch(t.parser.get_train_set(),t.model,t.optimizer,0,ev,None,limit=6)
    if not t.raw_stats["objects"] or not t.raw_stats["paste_cells_after_aug"]:
        raise ValueError("No effective CP in smoke training")
    for arm in RUNS:
        old = json.loads((OLD_PRE/arm/"smoke.json").read_text())
        if t.initial_hash!=old["initial_model"] or t.raw_stats["scan_order_sha256"]!=old["stats"]["scan_order_sha256"]:
            raise ValueError("Initial model or scan order differs: "+arm)
    valid = t.parser.get_valid_set()
    if (t.parser.valid_sequences!=[8] or len(valid.dataset)!=4071 or valid.dataset.is_train or
            valid.dataset.copy_paste_prob!=0 or t.encoder.training or digest(t.encoder)!=before or
            any(p.requires_grad or p.grad is not None for p in t.encoder.parameters()) or
            not t.optimizer.state or any(int(v["step"])!=6 for v in t.optimizer.state.values())):
        raise ValueError("Validation split/CP, optimizer steps, or encoder freeze changed")
    t.validate(islice(valid,1),t.model,ev,t.parser.get_xentropy_class_string)
    if not np.isfinite(t.last_metrics["loss"]) or digest(t.model)==t.initial_hash:
        raise ValueError("Invalid validation loss or optimizer did not update model")
    return dict(examples=examples,encoder_state=before,optimizer_steps=6,stats=t.raw_stats,
                validation_one_batch=t.last_metrics,validation_scans=len(valid.dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action",required=True,choices=("smoke","train"))
    parser.add_argument("--dataset",default="SemanticKitti")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4)
    smoke_dir = PRE/"smoke"
    arch,data = recipe(24)
    identity = pins(args.dataset)
    prior = protected()
    verify_gate(args.dataset)
    if args.action=="train":
        report = json.loads((smoke_dir/"smoke.json").read_text())
        if not report["passed"] or report["pins"]!=identity or report["protected"]!=prior:
            raise RuntimeError("Smoke or protected artifacts changed")
        for row in json.loads((DB/"manifest.json").read_text()):
            if sha256(DB/row["file"])!=row["sha256"]:
                raise ValueError("Changed donor: "+row["donor_id"])
    directory = RUN if args.action=="train" else smoke_dir
    directory.mkdir(exist_ok=False,parents=True)
    logger.add(directory/"log.txt")
    write(directory/"command.json",sys.argv)
    (directory/"arch_cfg.yaml").write_text(yaml.safe_dump(arch,sort_keys=False))
    (directory/"data_cfg.yaml").write_text(yaml.safe_dump(data,sort_keys=False))
    t = PaperTrainer(arch,data,args.dataset,str(directory),logger)
    try:
        params = sum(p.numel() for p in t.model.parameters())
        if params!=28869002 or {c:len(t.donors.groups[c]) for c in CLASSES}!=EXPECTED:
            raise ValueError("Model size or donor counts changed")
        if args.action=="smoke":
            results = smoke(t)
            if prior!=protected():
                raise RuntimeError("Historical runs changed during preflight")
            write(smoke_dir/"smoke.json",dict(passed=True,initial_model=t.initial_hash,parameters=params,
                                             pins=identity,protected=prior,**results))
        else:
            if t.initial_hash!=report["initial_model"]:
                raise ValueError("Scratch initialization differs from matched smoke")
            write(directory/"metadata.json",dict(pid=os.getpid(),scratch=True,initial_model=t.initial_hash,
                    parameters=params,pins=identity,donor_counts=EXPECTED,gpu=torch.cuda.get_device_name()))
            logger.info("E-PN.1e scratch PID={} BS=2 budget=24 init={}",os.getpid(),t.initial_hash)
            t.train()
            from report_pnonly_paper9 import report_comparison
            report_comparison(directory)
    finally:
        t.writer.close()


if __name__=="__main__":
    main()
