"""Passive E.1e donor observation; no sampling, scoring or placement logic here."""
import csv
import json
from collections import Counter
from itertools import chain

import numpy as np

from lib.utils.raw_point_copy_paste_e1e import CLASSES

NAMES = dict(zip(CLASSES, ("bicycle", "motorcycle", "truck", "other-vehicle", "person",
                           "bicyclist", "motorcyclist", "pole", "traffic-sign")))
SMALL = (2, 3, 6, 7, 8, 18, 19)


class ObservedGroup:
    """Record the row chosen by E.1e, including duplicate draws rejected before load()."""
    def __init__(self, group, selected):
        self.group, self.selected = group, selected

    def __len__(self):
        return len(self.group)

    def __getitem__(self, index):
        row = self.group[index]
        self.selected.append(row["donor_id"])
        return row


class ObservedDatabase:
    def __init__(self, db, selected):
        self.groups = {k: ObservedGroup(v, selected) for k, v in db.groups.items()}
        self.load = db.load


def empty():
    return dict(selected=Counter(), pasted=Counter(), scans=Counter(), attempted=Counter(), class_scans=Counter())


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        for row in chain((first,),rows):
            writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    temp.replace(path)


class Coverage:
    def __init__(self, groups):
        self.ids = {c: tuple(row["donor_id"] for row in groups[c]) for c in CLASSES}
        self.classes = {d:c for c, ids in self.ids.items() for d in ids}
        if not all(self.ids.values()) or sum(map(len,self.ids.values())) != len(self.classes):
            raise ValueError("Empty class or duplicate donor ID")
        self.epoch, self.current, self.total = -1, empty(), empty()

    def add(self, epoch, selected, pasted, stats):
        if self.epoch != epoch:
            if self.epoch+1 != epoch:
                raise ValueError("Nonsequential coverage epoch")
            self.current, self.epoch = empty(), epoch
        sc = Counter(str(self.classes[d]) for d in selected)
        pc = Counter(str(self.classes[d]) for d in pasted)
        n = len(pasted)
        if (n > 3 or len(set(pasted)) != n or not set(pasted).issubset(selected)
                or sc != Counter(stats["class_attempts"]) or pc != Counter(stats["class_successes"])
                or (selected and not stats["attempted_scans"])):
            raise ValueError("Donor events do not match E.1e placement statistics")
        for counts in (self.current,self.total):
            counts["selected"].update(selected)
            counts["pasted"].update(pasted)
            counts["scans"][n] += 1
            if stats["attempted_scans"]:
                counts["attempted"][n] += 1
            for cid, number in pc.items():
                counts["class_scans"][int(cid),number] += 1

    def state(self):
        return dict(epoch=self.epoch,current=self.current,total=self.total)

    def restore(self, state):
        self.epoch, self.current, self.total = state["epoch"], state["current"], state["total"]

    def rows(self, counts):
        for c, ids in self.ids.items():
            used = np.sort(np.array([counts["pasted"][key] for key in ids],dtype=np.int64))
            selected = sum(counts["selected"][key] for key in ids)
            n, unique, pasted = len(ids), int(np.count_nonzero(used)), int(used.sum())
            scans = sum(counts["scans"].values())
            class_hist = [counts["class_scans"][c,j] for j in (1,2,3)]
            # Population Gini including zero-use donors (zero by convention for no use).
            gini = float((2*np.arange(1,n+1)-n-1)@used)/(n*pasted) if pasted else 0.
            yield dict(epoch=self.epoch,learning_id=c,name=NAMES[c],registered=n,selected=selected,
                       pasted=pasted,unique_pasted=unique,unused=n-unique,coverage_pct=100*unique/n,
                       selection_success_pct=100*pasted/selected if selected else None,
                       usage_std=float(used.std()),usage_max=int(used[-1]),usage_gini=gini,
                       **{f"class_scans_{j}":v for j,v in enumerate([scans-sum(class_hist),*class_hist])},
                       **{f"all_scans_{j}":counts["scans"][j] for j in range(4)},
                       **{f"cp_attempted_scans_{j}":counts["attempted"][j] for j in range(4)})

    def usage(self):
        for c, ids in self.ids.items():
            for d in ids:
                yield dict(epoch=self.epoch,learning_id=c,name=NAMES[c],donor_id=d,
                           epoch_selected=self.current["selected"][d],epoch_pasted=self.current["pasted"][d],
                           cumulative_selected=self.total["selected"][d],cumulative_pasted=self.total["pasted"][d])
