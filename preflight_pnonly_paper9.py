"""Replay the lab's train-only E.1e budget selection and verify the donor sources."""
import argparse
from collections import Counter
from itertools import groupby
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from build_donors_e1e import DB, LABELS, audit_donor
from train_c2_pnonly_rawcp import RUNS, config, verify_gate, write
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti
from lib.utils.pnonly_rawcp import encoder_precision, sha256
from lib.utils.raw_point_copy_paste_e0c import TRAIN_SEQUENCES
from lib.utils.raw_point_copy_paste_e1e import CLASSES, CombinedDonors, augment

RUN = Path("logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2")
PRE = RUN.with_name(RUN.name+"_preflight")
OVERLAY = Path("config/arch/sjnet_pointnet_e1e_paper3_9class.yaml")
LAB_SHA = "e5eb84d29ace8784192575f5a455e0b3bbef81d1"
NEW_MANIFEST = "5219c6e2394c7eae4781f49af04e509678aeaf8d2c641fce53cf1cb4e6a17be0"


def recipe(budget):
    arch, data = config("cp3")
    if arch != yaml.safe_load((RUNS["cp3"]/"arch_cfg.yaml").read_text()):
        raise ValueError("Home 5-class recipe changed")
    overlay = yaml.safe_load(OVERLAY.read_text())
    cp = yaml.safe_load(Path(overlay["base"]).read_text())["copy_paste"]
    extra = overlay["copy_paste"]
    cp["paper"]["allowed_background"].update(extra.pop("additional_background"))
    cp["paper"]["max_overlap"].update(extra.pop("additional_overlap"))
    if budget not in extra["calibration_budgets"]:
        raise ValueError("Not a lab budget")
    cp.update(extra, search_budget=budget)
    arch["raw_copy_paste"] = cp
    return arch, data


def audit(root, data, donors):
    verify_gate(root)
    prov = json.loads((DB/"provenance.json").read_text())
    if (not prov["complete"] or tuple(prov["sequences"]) != TRAIN_SEQUENCES or prov["source_scans"] != 19130
            or sha256(DB/"manifest.json") != NEW_MANIFEST or sha256(LABELS) != prov["labels_sha256"]
            or sha256("build_donors_e1e.py") != prov["code_sha256"]):
        raise ValueError("Unexpected E.1e provenance")
    lookup = np.full(65536, -1)
    for k,v in data["learning_map"].items():
        lookup[k] = v
    rows = json.loads((DB/"manifest.json").read_text())
    def key(r):
        return r["source_sequence"], r["source_frame"]
    for (seq,frame), group in groupby(sorted(rows,key=key),key):
        folder = Path(root)/"sequences"/seq
        scan, label = folder/"velodyne"/(frame+".bin"), folder/"labels"/(frame+".label")
        source = dict(bin_sha256=sha256(scan),packed_sha256=sha256(label))
        pts, packed = np.fromfile(scan,"<f4").reshape(-1,4), np.fromfile(label,"<u4")
        for row in group:
            if row["source"] != source or row["code_sha256"] != prov["code_sha256"] or not row["point_count"]:
                raise ValueError(row["donor_id"])
            audit_donor(DB/row["file"],row,pts,packed,lookup)
    return dict(groups={c:len(donors.groups[c]) for c in CLASSES},new_donors=len(rows),
                sequences=prov["sequences"],manifest_sha256=NEW_MANIFEST)


def split(files):
    rng = np.random.default_rng(0)
    pilot,held = [],[]
    for seq in TRAIN_SEQUENCES:
        indices = [i for i,p in enumerate(files) if p.parent.parent.name==seq]
        draw = rng.choice(indices,28,replace=False).tolist()
        pilot.extend(draw[:8])
        held.extend(draw[8:])
    return pilot,held


def calibrate(raw, donors, cp, mapping):
    pilot,_ = split(raw.files)
    budgets = cp["calibration_budgets"]
    attempts, triples = Counter(), Counter()
    with encoder_precision():
        for i,idx in enumerate(pilot):
            sample = raw[idx]
            for b in (budgets if i%2==0 else reversed(budgets)):
                s = dict(sample,stats=dict(sample["stats"]))
                augment(s,donors,mapping,dict(cp,search_budget=b),"cuda")
                attempts[b] += s["stats"]["attempted_scans"]
                triples[b] += len(s["placement"] or []) == 3
    rates = {b:triples[b]/attempts[b] for b in budgets}
    passing = [b for b in budgets if rates[b]>=.70]
    selected = min(passing) if passing else max(budgets,key=rates.get)
    return dict(selected=selected,indices=pilot,attempts=attempts,triples=triples,rates=rates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",default="SemanticKitti")
    a = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4)
    PRE.mkdir(exist_ok=True,parents=True)
    arch,data = recipe(24)
    cp = arch["raw_copy_paste"]
    raw = SemanticKitti(a.dataset,data,cp,enabled=False)
    donors = CombinedDonors(raw.database,cp["new_database"])
    inventory = audit(a.dataset,data,donors)
    print("Donor audit:",inventory,flush=True)
    result = calibrate(raw,donors,cp,data["learning_map"])
    print("Calibration:",result["rates"],"selected:",result["selected"],flush=True)
    write(PRE/"calibration.json",dict(lab_commit=LAB_SHA,dataset=str(Path(a.dataset).resolve()),
                                     inventory=inventory,**result))
