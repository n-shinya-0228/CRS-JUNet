"""E.1c raw inputs with the cached C.2-PNOnly channel/augmentation contract."""
import hashlib
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

from generate_point_features import load_encoder
from lib.utils.pointnet_copy_paste_e0 import sha256
from lib.utils.raw_point_copy_paste_e0b import regenerate_hybrid
from lib.utils.raw_point_copy_paste_e0c import CLASSES, ENCODER_SHA256, TRAIN_SEQUENCES, DonorDatabase

ENCODER = Path("point_encoder_runs/best_point_encoder.pth")
DB = Path("copy_paste_database_e0c_trainonly")
MANIFEST = "4f4f885b73a0294e2a477f1fbf81f862391233212e23718cd0c18405b9ff78b2"


def audit_database(root, mapping):
    if sha256(DB/"manifest.json") != MANIFEST:
        raise ValueError("E.0c manifest changed")
    db = DonorDatabase(DB, mapping)
    seen = set()
    prev = None
    frames = set()
    counts, sequences = Counter(), Counter()
    for row in db.rows:
        seq, frame, inst = row["source_sequence"], row["source_frame"], row["source_instance_id"]
        if (seq not in TRAIN_SEQUENCES or len(frame) != 6 or not frame.isdigit()
                or (seq, frame, inst) in seen):
            raise ValueError("Invalid or duplicate source")
        seen.add((seq, frame, inst))
        if prev != (seq, frame):
            base = Path(root)/"sequences"/seq
            buf = (base/"velodyne"/(frame+".bin")).read_bytes()
            lab = (base/"labels"/(frame+".label")).read_bytes()
            hashes = [hashlib.sha256(v).hexdigest() for v in (buf, lab)]
            points = np.frombuffer(buf, "<f4").reshape(-1,4)
            labels = np.frombuffer(lab, "<u4")
            instances = labels >> 16
            prev = (seq,frame)
            frames.add(prev)
        if hashes != [row["source"][k] for k in ("bin_sha256","label_sha256")]:
            raise ValueError(f"Source hash mismatch: {seq}/{frame}")
        patch = db.load(row)  # checks object SHA, schema, packed IDs, relative XYZ and quality
        take = instances == inst
        selected = points[take]
        with np.load(DB/row["file"], allow_pickle=False) as d:
            if not (np.array_equal(selected[:,:3], d["xyz_original"])
                    and np.array_equal(selected[:,3], d["remission"])
                    and np.array_equal(labels[take], d["packed_labels"])
                    and all(mapping[int(v)] == row["learning_id"] for v in np.unique(patch[:,4]))):
                raise ValueError(f"Source instance differs: {row['donor_id']}")
        counts[row["learning_id"]] += 1
        sequences[seq] += 1
    if len(seen) != 11274 or set(counts) != set(CLASSES):
        raise ValueError("Incomplete train-only DB")
    return dict(donors=len(seen), source_frames=len(frames), classes=counts, sequences=sequences,
                manifest_sha256=MANIFEST, encoder_sha256=ENCODER_SHA256)


def frozen(device):
    if sha256(ENCODER) != ENCODER_SHA256:
        raise ValueError("Unexpected PointNet encoder")
    with torch.random.fork_rng(devices=[]):
        encoder, _ = load_encoder(ENCODER, 16, device)
    return encoder


@contextmanager
def encoder_precision():
    precision = torch.get_float32_matmul_precision()
    det = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(det, warn_only=warn)
        torch.set_float32_matmul_precision(precision)


def regenerate(sample, encoder, mapping):
    with encoder_precision(), torch.no_grad():
        r = regenerate_hybrid(sample["points"], sample["packed"], encoder, mapping, sample["paste_points"])
    # E.1c computes legacy projection metadata; HC7 is never sent to the model.
    point = r["point16"].half().float()
    height = (r["raw7"][0].half().float().clamp(-5,15)-1.)/5.
    return point, r["mask"], r["label"], height, r["paste_mask"]


def augment(tensors, seed):
    gen = torch.Generator().manual_seed(seed)
    torch.rand(1, generator=gen)  # same draw sequence as CP-disabled cached dataset
    roll = int(torch.randint(0, 512, (1,), generator=gen))
    point, mask, label, height, paste = [v.roll(roll,-1) for v in tensors]
    if torch.rand(1, generator=gen) > .5:
        point, mask, label, height, paste = [v.flip([-1]) for v in (point,mask,label,height,paste)]
    dropped = 0
    if torch.rand(1, generator=gen) > .5:
        keep = torch.rand((512,512), generator=gen) > .10
        dropped = int(((~keep) & mask[0].bool() & (label != 0)).sum())
        point, mask, height, paste = (v * keep for v in (point,mask,height,paste))
    return (point, mask, label, height, paste), dropped


class Counts:
    def __init__(self):
        self.t = Counter()
        self.classes = {str(i): Counter(attempts=0, objects=0, points=0) for i in CLASSES}
        self.reject = Counter()

    def add(self, s, paste, lost):
        r = s["stats"]
        for k in ("scans","attempted_scans","successful_scans","fallback","candidate_trials","added_points"):
            self.t[k] += r[k]
        self.t["objects"] += sum(r["class_successes"].values())
        self.t["paste_cells_after_aug"] += int(paste.sum())
        self.t["nonzero_labels_on_dropped_cells"] += lost
        self.reject.update(r["rejection_reasons"])
        for k,v in r["class_attempts"].items():
            self.classes[k]["attempts"] += v
        for p in s["placement"] or []:
            c = self.classes[str(p["learning_id"])]
            c["objects"] += 1
            c["points"] += p["added_points"]

    def result(self):
        return dict(**self.t, success_rate=self.t["successful_scans"]/max(1,self.t["attempted_scans"]),
                    classes=self.classes, rejection_reasons=self.reject)
