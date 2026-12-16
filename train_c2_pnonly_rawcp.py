"""Matched PNOnly RawCP experiment. Formal runs require two real-data smoke reports."""
import argparse
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from loguru import logger

from train_pointnet_c2_pnonly import ARCH, LABELS, verify_run_recipe, iouEval
from trainer_C2_PNOnly_RawCP import RawTrainer, digest
from lib.utils.pnonly_rawcp import DB, ENCODER, MANIFEST, audit_database, regenerate, sha256
from lib.utils.pointnet_copy_paste_e0 import ambiguous_priority_cells
from lib.utils.raw_point_copy_paste_e0c import CLASSES, ENCODER_SHA256

BASE = Path("logs/SJNet3_C2_PointNetOnly_CP0_bs2")
PRE = Path("logs/SJNet3_C2_PNOnly_RawCP_preflight")
RUNS = dict(cp0=Path("logs/SJNet3_C2_PNOnly_RawCP0_bs2"),
            cp3=Path("logs/SJNet3_C2_PNOnly_RawCP_Basic3_bs2"))
LAB = "439eb646da13c303bf71c2926cb794e7c5a186c3"
FILES = [Path(__file__), Path("lib/trainer/trainer_C2_PNOnly_RawCP.py"), Path("lib/utils/pnonly_rawcp.py"),
         Path("lib/dataset/SemanticKitti_PointNet_BasicRawCopyPaste_E1c.py"),
         Path("lib/dataset/SemanticKitti_PointNet_RawCopyPaste_E1.py"),
         *(Path("lib/utils")/(v+".py") for v in ("raw_point_copy_paste_basic_e1c","raw_point_copy_paste_e0b",
           "raw_point_copy_paste_e0c","pointnet_copy_paste_e0","laserscan_Pointnet","laserscan_Polar3","laserscan_Polar4")),
         Path("generate_point_features.py"), Path("lib/trainer/trainer_C2_PointNetOnly.py"),
         Path("lib/models/SJNet3_C2_PointNetOnly.py"), Path("lib/dataset/SemanticKitti_PointNetOnly.py"),
         ARCH, LABELS]


def config(arm):
    arch, data = (yaml.safe_load(p.read_text()) for p in (ARCH, LABELS))
    verify_run_recipe(arch, data)
    arch["train"]["batch_size"] = 2
    if (arch != yaml.safe_load((BASE/"arch_cfg.yaml").read_text())
            or data != yaml.safe_load((BASE/"data_cfg.yaml").read_text())):
        raise ValueError("Cached PNOnly bs2 recipe changed")
    arch["raw_copy_paste"] = dict(mode="basic", enabled=arm=="cp3", probability=.5 if arm=="cp3" else 0.,
                                  max_objects_per_scan=3, max_candidate_trials=10, donor_database=str(DB))
    return arch, data


def signature(root):
    return dict(root=str(Path(root).resolve()), lab=LAB, source=[sha256(p) for p in FILES],
                manifest=sha256(DB/"manifest.json"), encoder=sha256(ENCODER))


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def verify_gate(root):
    identifier = signature(root)
    if identifier["manifest"] != MANIFEST or identifier["encoder"] != ENCODER_SHA256:
        raise ValueError("Source assets changed")
    db = json.loads((PRE/"database.json").read_text())
    if db["donors"] != 11274 or db["manifest_sha256"] != MANIFEST or set(db["sequences"]) - {
            "00","01","02","03","04","05","06","07","09","10"}:
        raise ValueError("Missing verified train-only database")
    reports = [json.loads((PRE/arm/"smoke.json").read_text()) for arm in RUNS]
    if not all(r["signature"] == identifier and r["passed"] for r in reports):
        raise ValueError("Preflight is stale or incomplete")
    a,b = reports
    if (a["initial_model"] != b["initial_model"] or a["stats"]["scan_order_sha256"] != b["stats"]["scan_order_sha256"]
            or a["stats"]["objects"] or not b["stats"]["successful_scans"]):
        raise ValueError("Unmatched OFF/ON initialization, order or ineffective CP")
    # Detect corruption even in donors that the smoke did not sample.
    for row in json.loads((DB/"manifest.json").read_text()):
        if sha256(DB/row["file"]) != row["sha256"]:
            raise ValueError("Changed donor: "+row["file"])


def plot_pair(path, before, after):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(fig)
    for axes, t, name in zip(fig.subplots(2,3), (before,after), ("Before","After")):
        for ax, values, title in zip(axes,(t[2], t[1][0], t[4][0]),("Label","Observation","Pasted cells")):
            ax.imshow(values.numpy(), origin="lower", interpolation="nearest", aspect="auto",
                      vmin=0, vmax=19 if title=="Label" else 1)
            ax.set_title(f"{name}: {title}")
            ax.set_axis_off()
    fig.savefig(path,dpi=140)


def audit_samples(t, directory):
    firsts = {p.parent.parent.name:i for i,p in reversed(list(enumerate(t.raw.files)))}
    rows = []
    for i in firsts.values():
        s = t.raw[i]
        path = t.raw.files[i]
        original = np.fromfile(path, "<f4").reshape(-1,4)
        packed = np.fromfile(path.parent.parent/"labels"/(path.stem+".label"), "<u4")
        if not (np.array_equal(original, s["points"][:len(original)])
                and np.array_equal(packed, s["packed"][:len(original)])):
            raise ValueError("Basic is not append-only")
        clean = dict(s, points=original, packed=packed, paste_points=None)
        x, m, y, h, paste = regenerate(clean,t.encoder,t.DATA["learning_map"])
        cached = t.cached_reference[i]
        if s["scan_id"] != cached[4]+"/"+Path(cached[5]).stem or paste.any():
            raise ValueError("Reference frame mismatch")
        # Sparse PN caches and legacy polar projection can differ at bin boundaries.
        sparse, occ = t.cached_reference.load_pointnet_feature(str(t.cached_reference.scan_files[i]))
        diff = (x-sparse).abs()
        same = m[0].bool() & cached[1][0].bool()
        tied = ambiguous_priority_cells(original,packed,t.DATA["learning_map"])
        ld = y != cached[2]
        row = dict(scan=s["scan_id"], pn_sparse_cell_id_diff=int((occ != m[0].bool()).sum()),
                   pn_value_differences=int(diff.count_nonzero()), max_pn_error=float(diff.max()),
                   cached_input_value_differences=int((x!=cached[0]).sum()),
                   mask_cells_different=int((m!=cached[1]).sum()), label_cells_different=int(ld.sum()),
                   label_tied_priority=int((same & ld & tied).sum()), label_outside_common=int((ld & ~same).sum()),
                   label_other_common=int((same & ld & ~tied).sum()),
                   height_max_abs_difference=float((h-cached[8]).abs().max()))
        rows.append(row)
        if row["pn_sparse_cell_id_diff"] or row["max_pn_error"] > .01:
            raise ValueError(f"Encoder/cache check failed: {row}")
    return sorted(rows,key=lambda r:r["scan"])


def smoke(t, directory, root):
    fp = digest(t.encoder)
    comparison = audit_samples(t, directory)
    selections = []
    for i in range(32):
        s = t.raw[i]
        placements = s["placement"] or []
        stats = s["stats"]
        selections.append(dict(scan=s["scan_id"],attempt=stats["attempted_scans"],
                               classes=[p["learning_id"] for p in placements],
                               objects=len(placements),rejections=stats["rejection_reasons"]))
        if not placements:
            continue
        inst = [p["synthetic_instance_id"] for p in placements]
        take = s["paste_points"]
        ids = s["packed"] >> 16
        if (len(inst)>3 or len(set(inst))!=len(inst) or set(inst) & set(ids[~take])
                or set(ids[take])!=set(inst) or any(p["learning_id"] not in CLASSES for p in placements)):
            raise ValueError("Incorrect pasted instance IDs or classes")
        for p in placements:
            donor = s["packed"][ids==p["synthetic_instance_id"]] & 65535
            if {t.DATA["learning_map"][int(v)] for v in np.unique(donor)} != {p["learning_id"]}:
                raise ValueError("Donor semantic mismatch")
        if not (directory/"paste_example.png").exists():
            before = regenerate(dict(s,points=s["before_points"],packed=s["packed"][~take],paste_points=None),
                                t.encoder,t.DATA["learning_map"])
            after = regenerate(s,t.encoder,t.DATA["learning_map"])
            if not after[-1].any() or (after[-1]>after[1]).any() or torch.equal(before[0],after[0]):
                raise ValueError("Paste grid/point regeneration failure")
            plot_pair(directory/"paste_example.png",before,after)
    ev = iouEval(20,t.device,[0])
    t.train_epoch(t.parser.get_train_set(),t.model,t.optimizer,0,ev,None,limit=6)
    if t.raw.enabled != bool(t.raw_stats["objects"]) or t.raw.enabled != bool(t.raw_stats["paste_cells_after_aug"]):
        raise ValueError("Unexpected actual paste count")
    valid = t.parser.get_valid_set()
    if (t.parser.valid_sequences != [8] or len(valid.dataset)!=4071 or valid.dataset.is_train
            or valid.dataset.copy_paste_prob != 0):
        raise ValueError("Wrong validation data")
    t.validate(islice(valid,1),t.model,ev,t.parser.get_xentropy_class_string)
    if not np.isfinite(t.last_metrics["loss"]) or fp != digest(t.encoder):
        raise ValueError("Bad validation or frozen encoder changed")
    write(directory/"smoke.json",dict(passed=True,signature=signature(root),initial_model=t.initial_hash,
            parameters=sum(p.numel() for p in t.model.parameters()),frozen_encoder_state=fp,
            stats=t.raw_stats,cache_comparison=comparison,selection_audit=selections,
            validation_one_batch=t.last_metrics))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--action",choices=("audit-db","smoke","check","train"),required=True)
    cli.add_argument("--arm",choices=tuple(RUNS))
    cli.add_argument("--dataset",default="SemanticKitti")
    args=cli.parse_args()
    if args.action in ("smoke","train") and not args.arm:
        cli.error("--arm is required")
    arch,data=config(args.arm)
    if args.action=="audit-db":
        PRE.mkdir(exist_ok=True,parents=True)
        write(PRE/"database.json", audit_database(args.dataset,data["learning_map"]))
        return
    if args.action in ("train","check"):
        verify_gate(args.dataset)
        if args.action=="check":
            print("Matched raw CP0/CP3 gates passed; no training started.")
            return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4)
    directory = RUNS[args.arm] if args.action=="train" else PRE/args.arm
    directory.mkdir(parents=True,exist_ok=False)
    logger.add(directory/"log.txt")
    write(directory/"command.json",sys.argv)
    (directory/"arch_cfg.yaml").write_text(yaml.safe_dump(arch,sort_keys=False))
    (directory/"data_cfg.yaml").write_text(yaml.safe_dump(data,sort_keys=False))
    t=RawTrainer(arch,data,args.dataset,str(directory),logger)
    try:
        if args.action=="smoke":
            smoke(t,directory,args.dataset)
        else:
            t.train()
    finally:
        t.writer.close()


if __name__=="__main__":
    main()
