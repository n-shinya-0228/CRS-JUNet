"""H.0b: one forward per inference path, four postprocessing conditions."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from lib.dataset.Parser_PointNet import SemanticKitti, bev_collate_fn
from lib.models.SJNet3 import SJNet3
from lib.models.SJNet3_PointNet_Gated_Local3 import SJNet3_PointNet_Gated_Local3
from lib.models.SJNet3_PointNet_Gated_Local3_ClassAlpha import (
    ALPHA_TABLE, CLASS_NAMES, SJNet3_PointNet_Gated_Local3_ClassAlpha, build_alpha_maps,
)
from lib.utils.ioueval import iouEval
from lib.utils.pointnet_copy_paste_e0 import normalize_handcrafted


def read(path):
    return json.loads(path.read_text())


CFG = read(HERE / "evaluation_config.json")
PLAN = read(HERE / "evaluation_plan.json")
MAN = read(HERE / PLAN["manifest"])
RUNS = MAN["evaluations"]
D2 = {"D2_Hard", "D2_Soft"}
DATA = ROOT / CFG["dataset"]
CACHE = ROOT / MAN["cache_metadata_check"]["manifest"]
RULES = ((7, 2), (8, 3))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def height(x):
    return x[:, 0] * 5.0 + 1.0


def variants(logits, low):
    raw = logits.argmax(dim=1)
    preds = {key: raw.clone() for key in "ABC"}
    preds["D"] = raw
    for (src, dst), enabled in zip(RULES, ("AB", "AC")):
        change = (raw == src) & low
        for key in enabled:
            preds[key][change] = dst
    return preds


def metrics(matrix):
    # Use the historical evaluator, including its removal of BOTH axes of ID 0.
    ev = iouEval(20, torch.device("cpu"), [0])
    ev.conf_matrix = torch.as_tensor(matrix, dtype=torch.long)
    mean, iou = ev.getIoU()
    tp, fp, fn = ev.getStats()
    classes = {}
    for i in range(1, 20):
        t, p, n = int(tp[i]), int(fp[i]), int(fn[i])
        classes[CLASS_NAMES[i]] = dict(id=i, iou=float(iou[i]), tp=t, fp=p, fn=n,
                                      precision=t / max(t+p, 1), recall=t / max(t+n, 1))
    groups = {k: float(iou[ids].mean()) for k, ids in CFG["groups"].items()}
    return dict(miou=float(mean), accuracy=float(ev.getacc()), **groups, classes=classes,
                confusion_pred_by_gt=matrix.tolist())


class Counts:
    def __init__(self):
        self.cm = {k: np.zeros((20, 20), np.int64) for k in "ABCD"}
        self.low = np.zeros((20, 20), np.int64)

    def update(self, logits, low, labels, smoke_x=None):
        require(logits.shape == (len(labels), 20, *labels.shape[1:]) and
                logits.dtype == torch.float32 and torch.isfinite(logits).all(), "Invalid logits")
        preds = variants(logits, low)
        # Compact, integer histograms. No per-scan predictions leave this batch.
        for key, pred in preds.items():
            codes = (pred * 20 + labels).flatten()
            if key == "D":
                counts = torch.bincount(codes + 400 * low.flatten(), minlength=800).view(2,20,20).cpu().numpy()
                self.low += counts[1]
                self.cm[key] += counts.sum(0)
            else:
                self.cm[key] += torch.bincount(codes, minlength=400).view(20,20).cpu().numpy()
        if smoke_x is not None:
            # Smoke covers exactly one batch. Compare against the historical evaluator.
            from evaluate_pointnet_fixed_alpha_sensitivity import original_predictions
            expected = original_predictions(logits, smoke_x[:, :-1])
            require(torch.equal(expected, preds["A"]), "A prediction mismatch")
            ev = iouEval(20, logits.device, [0])
            ev.addBatch(expected, labels)
            require(np.array_equal(ev.conf_matrix.cpu().numpy(), self.cm["A"]), "A matrix mismatch")
            raw = logits.argmax(1)
            for key, pred in preds.items():
                allowed = ((raw == 7) & (key in "AB")) | ((raw == 8) & (key in "AC"))
                require(torch.equal(pred, torch.where(allowed, expected, raw)), f"Invalid rewrite {key}")

    def finish(self, scans):
        raw = self.cm["D"]
        require(raw.sum() == scans*512*512, "Wrong cell count")
        stats = {}
        for key, matrix in self.cm.items():
            expected = raw.copy()
            changes = {}
            for (src, dst), enabled in zip(RULES, ("AB", "AC")):
                gt = self.low[src] if key in enabled else np.zeros(20, np.int64)
                expected[src] -= gt
                expected[dst] += gt
                n = int(gt[1:].sum())
                lost, gained = int(gt[src]), int(gt[dst])
                changes[f"{src}_to_{dst}"] = dict(by_gt_including_ignore=gt.tolist(),
                    evaluated=n, ignored=int(gt[0]), correct_before=lost, correct_after=gained,
                    source_tp_lost=lost, source_fp_removed=n-lost, destination_fp_added=n-gained,
                    wrong_to_wrong=n-lost-gained)
            require(np.array_equal(matrix, expected), f"Unexpected changes: {key}")
            stats[key] = dict(**metrics(matrix), rewrites=changes)
        for s in stats.values():
            s["delta_vs_A_pp"] = {k:100*(s[k]-stats["A"][k]) for k in ("miou","accuracy",*CFG["groups"])}
            s["class_delta_vs_A_pp"] = {n:100*(v["iou"]-stats["A"]["classes"][n]["iou"])
                                        for n,v in s["classes"].items()}
        target = {}
        for i in (2,3,7,8):
            # Same effective support as getStats: exclude predictions of ID 0.
            n, below = int(raw[1:,i].sum()), int(self.low[1:,i].sum())
            target[CLASS_NAMES[i]] = dict(support=n, below=below, at_or_above=n-below,
                fraction_below=below/n if n else None, fraction_at_or_above=(n-below)/n if n else None)
        return dict(conditions=stats, target_height=target)


class HandOnly(torch.utils.data.Dataset):
    """Validation subset of c873d608:SemanticKitti_Polar9, without its training dependencies."""
    def __init__(self):
        self.scan_files = sorted((DATA/"sequences/08/polar_512_prlb").glob("*.pt"))

    def __len__(self):
        return len(self.scan_files)

    def __getitem__(self, index):
        p = self.scan_files[index]
        with gzip.open(p, "rb") as f:
            sample = torch.load(f, map_location="cpu", weights_only=True)
        hand = normalize_handcrafted(sample["proj_tensor"].float())
        mask = sample["mask_t"].float()
        return (hand, mask, sample["labels_t"].long(), [], "08", p.stem+".label",
                *([None]*8), torch.zeros_like(mask), None)


def dataset(ref):
    ck = MAN["checkpoints"][ref]
    arch = yaml.safe_load((ROOT/ck["arch"]).read_text())
    data = yaml.safe_load((ROOT/ck["labels"]).read_text())
    require(data["split"]["valid"] == [8] and [i for i,v in data["learning_ignore"].items() if v] == [0]
            and arch["train"]["batch_size"] == 3 and arch["model"]["name"] == ck["structure"],
            "Validation config changed")
    if ref == "8ch":
        return HandOnly()
    return SemanticKitti(str(DATA), [8], data["labels"], data["color_map"], data["learning_map"],
                         data["learning_map_inv"], arch["dataset"]["sensor"], is_train=False,
                         copy_paste_prob=0., pointnet_folder="pointnet_16ch", pointnet_feature_dim=16)


def check_cache():
    cache = read(CACHE)
    require(len(cache["scan_ids"]) == len(set(cache["scan_ids"])) == len(cache["entries"]) == 4071,
            "Sequence 08 incomplete")
    digest = hashlib.sha256(json.dumps(cache["entries"], sort_keys=True).encode()).hexdigest()
    require(digest == MAN["cache_metadata_check"]["sha256_entries"], "Manifest drift")
    for scan, pair in zip(cache["scan_ids"], cache["entries"]):
        for item in pair:
            path = DATA/item["path"]
            stat = path.stat()
            require(scan == "08/"+path.stem+".label" and stat.st_size == item["size"]
                    and stat.st_mtime_ns == item["mtime_ns"], f"Cache changed: {path}")
    return cache["scan_ids"]


def checkpoint(ref):
    rec = MAN["checkpoints"][ref]
    p = ROOT/rec["path"]
    require(sha(p) == rec["sha256"], f"Checkpoint changed: {ref}")
    obj = torch.load(p, weights_only=False, map_location="cpu", mmap=True)
    require(obj["epoch"] == rec["epoch"], "Wrong checkpoint epoch")
    for key, field in (("arch_cfg","arch"), ("data_cfg","labels")):
        if key in obj:
            require(obj[key] == yaml.safe_load((ROOT/rec[field]).read_text()), f"Mismatch: {key}")
    return obj["model_ema"]


def build(ref, state, device, two_pass=False):
    cls = SJNet3_PointNet_Gated_Local3_ClassAlpha if two_pass else (
        SJNet3 if ref == "8ch" else SJNet3_PointNet_Gated_Local3)
    model = cls(in_channels=MAN["checkpoints"][ref]["channels"], nclasses=20, drop=.3)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def infer(models, x, requested):
    if "single" in models:
        yield models["single"][0], models["single"][1](x)["logits"]
    if "two" in models:
        model = models["two"]
        first = model(x)["logits"]
        hard, soft = build_alpha_maps(first, x[:,23:24])
        yield "stage1", first
        for name, scale in (("D2_Hard",hard), ("D2_Soft",soft)):
            if name in requested:
                yield name, model(x, scale)["logits"]


def fingerprint(ref, device, limit):
    rec = MAN["checkpoints"][ref]
    paths = [HERE/"evaluate.py", HERE/"evaluation_config.json", HERE/"checkpoint_manifest.json",
             HERE/"evaluation_plan.json", CACHE, ROOT/rec["arch"], ROOT/rec["labels"],
             ROOT/MAN["D2"]["metadata"].replace("metadata.json","results.json")]
    paths += list((ROOT/"lib/models").glob("SJNet3_PointNet*.py"))
    paths += [ROOT/name for name in ("lib/models/SJNet3.py", "lib/utils/ioueval.py",
              "lib/utils/pointnet_copy_paste_e0.py", "lib/dataset/Parser_PointNet.py",
              "lib/dataset/SemanticKitti_PointNet.py")]
    return dict(checkpoint=rec["sha256"], epoch=rec["epoch"], limit=limit, device=str(device),
                gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
                torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                files={str(p.relative_to(ROOT)):sha(p) for p in paths})


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def reusable(path, name, identity):
    if not path.exists():
        return False
    obj = read(path)
    checksum = obj.pop("checksum", None)
    require(checksum == digest(obj) and obj["identity"] == identity and obj["route"] == name
            and obj["complete"] and obj["scans"] == (identity["limit"] or 4071)
            and set(obj["conditions"]) == set("ABCD"), f"Stale or invalid result: {path}")
    require(obj["status"] != "review", f"A reproduction needs review: {path}")
    return True


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    record = dict(obj, checksum=digest(obj))
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def compare(a, ref, rounded=False):
    tol = CFG["acceptance"]
    errors = {k:a[k]-ref[k] for k in ("miou","accuracy")}
    per = ref.get("class_iou", ref.get("per_class_iou"))
    diff = {n:a["classes"][n]["iou"]-v for n,v in per.items()}
    limit = tol["rounded_class_iou" if rounded else "class_iou"]
    ok = all(abs(v)<=tol[k] for k,v in errors.items()) and all(abs(v)<=limit for v in diff.values())
    result = dict(passed=ok, difference=errors, class_difference=diff)
    if "confusion_matrix" in ref:
        delta = np.array(a["confusion_pred_by_gt"])-np.array(ref["confusion_matrix"])
        result["confusion_L1"] = int(np.abs(delta).sum())
    return result


@torch.inference_mode()
def run_group(ref, names, ids, device, limit, resume):
    state = checkpoint(ref)  # verify actual file even when reusing a completed run
    identity = fingerprint(ref, device, limit)
    folder = HERE/"results"/digest(identity)
    paths = {name:folder/(name+".json") for name in names}
    pending = []
    for name in names:
        if paths[name].exists():
            require(resume, f"Already exists; specify --resume: {paths[name]}")
            if reusable(paths[name], name, identity):
                print("Reused", paths[name])
                continue
        pending.append(name)
    if not pending:
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(ref, pending, "model_ema", identity["epoch"], identity["checkpoint"], flush=True)
    models = {}
    meters = {n:Counts() for n in pending}
    if ref in pending:
        models["single"] = (ref, build(ref,state,device))
    if D2.intersection(pending):
        models["two"] = build(ref,state,device,True)
        meters["stage1"] = Counts()
    for entry in models.values():
        model = entry[1] if isinstance(entry, tuple) else entry
        require(not any(m.training for m in model.modules()), "Expected eval mode")
    ds = dataset(ref)
    require(len(ds)==4071, "Dataset size mismatch")
    if limit:
        ds = torch.utils.data.Subset(ds, range(limit))
    loader = torch.utils.data.DataLoader(ds, batch_size=3, num_workers=CFG["workers"],
              shuffle=False, drop_last=False, pin_memory=device.type=="cuda", collate_fn=bev_collate_fn)
    seen = 0
    for batch in loader:
        labels = batch[2].long().to(device)
        n = len(labels)
        batch_ids = [s+"/"+p for s,p in zip(batch[4], batch[5])]
        require(batch_ids == ids[seen:seen+n] and not batch[14].count_nonzero(), "Order or CP mismatch")
        x = torch.cat((batch[0], batch[1].float()), dim=1).to(device)
        require(x.shape==(3,MAN["checkpoints"][ref]["channels"],512,512) and x.dtype==torch.float32
                and labels.shape==(3,512,512) and labels.min()>=0 and labels.max()<20
                and torch.isfinite(x).all(), "Unexpected validation inputs")
        low = height(x) < CFG["threshold_m"]
        for name, logits in infer(models, x, pending):
            meters[name].update(logits, low, labels, x if limit else None)
            if limit:
                print(name, tuple(logits.shape), "A prediction+matrix and ABCD rewrites PASS")
        seen += n
        if seen == n or seen % 300 == 0:
            peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
            print(ref, pending, seen, "/", len(ds), "eval", tuple(x.shape),
                  f"peak_allocated_MiB={peak:.1f}", flush=True)
    require(seen==len(ds), "Partial scan set")
    require(identity==fingerprint(ref,device,limit) and sha(ROOT/MAN["checkpoints"][ref]["path"])==identity["checkpoint"],
            "Inputs changed during evaluation")
    check_cache()
    control = None
    if "stage1" in meters:
        control = meters["stage1"].finish(seen)["conditions"]["A"]
        old = read((ROOT/MAN["D2"]["metadata"]).with_name("results.json"))["results"]
    failed = []
    for name in pending:
        result = meters[name].finish(seen)
        checks = {}
        if not limit:
            a = result["conditions"]["A"]
            if name in D2:
                checks["stage1"] = compare(control,old["Baseline"])
                checks["A"] = compare(a,old[name])
            else:
                checks["A"] = compare(a,RUNS[name],name in ("8ch","C.2"))
        status = "smoke" if limit else ("pass" if all(v["passed"] for v in checks.values()) else "review")
        if status=="review":
            failed.append(name)
        result.update(identity=identity, route=name, scans=seen, complete=True, status=status,
                      checks=checks, stage1_A=control if name in D2 else None)
        save(paths[name],result)
        print(name,status,paths[name],flush=True)
    require(not failed, f"Do not interpret results before reviewing A: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(RUNS), default=PLAN["priority"]+PLAN["additional"])
    parser.add_argument("--device", choices=["cpu","cuda"], required=True)
    parser.add_argument("--smoke", action="store_true", help="only the first 3 scans; never reused as full results")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require((CFG["threshold_m"], CFG["scans"], CFG["batch_size"], CFG["sequence"])==(-.8,4071,3,"08")
            and list(ALPHA_TABLE)==MAN["D2"]["alpha_by_id"], "Protocol drift")
    device = torch.device(args.device)
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    ids = check_cache()
    for group in PLAN["groups"]:
        names = [n for n in group["outputs"] if n in args.models]
        if names:
            run_group(group["checkpoint_ref"],names,ids,device,3 if args.smoke else 0,args.resume)


if __name__ == "__main__":
    main()
