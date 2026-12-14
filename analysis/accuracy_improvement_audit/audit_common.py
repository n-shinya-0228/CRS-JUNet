"""Read-only inputs; all audit artifacts are local to this directory."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
NAMES = "unlabeled car bicycle motorcycle truck other-vehicle person bicyclist motorcyclist road parking sidewalk other-ground building fence vegetation trunk terrain pole traffic-sign".split()
CP9 = (2, 3, 4, 5, 6, 7, 8, 18, 19)
SM7 = (2, 3, 6, 7, 8, 18, 19)
RUNS = {"8ch": ROOT/"logs/SJNet3_step4.5_v2"}
for k in "abcdefg":
    parent = ROOT/("log_pointnet" if k in "ab" else "logs")
    RUNS["E1"+k] = next(d for d in parent.glob("*stepE1"+k+"_*") if "preflight" not in d.name)
def js(p):
    with Path(p).open() as f: return json.load(f)
def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
def rows(p):
    with Path(p).open(newline="") as f: yield from csv.DictReader(f)
def table(name, records):
    records = list(records)
    if not records: raise ValueError(name)
    keys = dict.fromkeys(k for row in records for k in row)
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(records)
def groups(per):
    return {k:sum(per[NAMES[i]] for i in ids)/len(ids) for k,ids in [("cp9",CP9),("small7",SM7)]}

