"""Build or resume the dedicated deterministic E-PN.1g training cache."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from lib.utils.epn1g_scan_cache import ScanCache
from lib.utils.pnonly_rawcp import frozen, encoder_precision
from lib.utils.raw_point_copy_paste_e0b import read_train_scan, regenerate_hybrid
from lib.utils.raw_point_copy_paste_e0c import TRAIN_SEQUENCES
from verify_epn1g_cache import PREFLIGHT

DEFAULT_PARENT = PREFLIGHT / "lab_deterministic" / "train_cache"


def record(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def compare_clean(base, full):
    ids = full["cell_ids"].numpy()
    valid = full["valid_points"]
    return (
        np.array_equal(base["cells"], ids)
        and np.array_equal(base["index"] >= 0, valid)
        and np.array_equal(base["index"][valid], full["point_cell_ids"])
        and torch.equal(torch.from_numpy(base["values"]), full["point16"].flatten(1)[:, ids].T.half())
        and torch.equal(torch.from_numpy(base["height"]), full["raw7"][0].flatten()[ids].half())
        and torch.equal(torch.from_numpy(base["labels"]).long(), full["label"].flatten()[ids])
    )


def generate(dataset, parent):
    arch_data = yaml.safe_load(Path("config/labels/semantic-kitti.yaml").read_text())
    mapping = arch_data["learning_map"]
    if {int(s) for s in TRAIN_SEQUENCES} != set(arch_data["split"]["train"]):
        raise ValueError("Training split differs from the home experiment")
    cache = ScanCache(parent, dataset, mapping, "cuda", create=True)
    encoder = frozen("cuda")
    ids = cache._train_scans()
    progress = cache.root / "build_progress.json"
    with (cache.root / "builder.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (cache.root / "build_result.json").exists():
            complete = cache.require_complete()
            print(json.dumps(complete), flush=True)
            return
        start = time.monotonic()
        prior = json.loads(progress.read_text()) if progress.exists() else {}
        prior_seconds = prior.get("active_seconds", 0.0)
        first_start = prior.get("first_start_utc", datetime.now(timezone.utc).isoformat())
        info = dict(key=cache.key, directory=str(cache.root), first_start_utc=first_start,
                    total_scans=len(ids), original_encoder_sha256=cache.spec["encoder"],
                    host_gpu=cache.spec["gpu"], generated_this_invocation=0, resumed_records=0,
                    data_bytes=0, verified_clean_scans=0)

        def update(phase, number):
            info.update(phase=phase, progress=number, active_seconds=prior_seconds + time.monotonic()-start)
            record(progress, info)
            print(f"{phase} {number}/{len(ids)}, {info['data_bytes'] / 2**30:.2f} GiB", flush=True)

        for mode in ("build", "verify_clean"):
            update(mode, 0)
            for i, scan in enumerate(ids, 1):
                seq, frame = scan.split("/")
                path = dataset / "sequences" / seq / "velodyne" / (frame + ".bin")
                points, packed = read_train_scan(path, mapping, TRAIN_SEQUENCES)
                if mode == "build":
                    present = cache.path(scan).is_file()
                    base = cache.build(scan, points, packed, encoder)
                    info["resumed_records" if present else "generated_this_invocation"] += 1
                    info["data_bytes"] += cache.path(scan).stat().st_size
                else:
                    base = cache.load(scan, points, packed)
                    with encoder_precision(), torch.no_grad():
                        reference = regenerate_hybrid(points, packed, encoder, mapping)
                    if not compare_clean(base, reference):
                        raise RuntimeError(f"Stored CP-OFF base differs from deterministic Full: {scan}")
                    info["verified_clean_scans"] += 1
                if not (np.isfinite(base["values"]).all() and np.isfinite(base["height"]).all()):
                    raise ValueError(f"Non-finite cache record: {scan}")
                if i % 250 == 0 or i == len(ids):
                    update(mode, i)
            if mode == "build":
                info["build_wall_seconds_this_invocation"] = time.monotonic()-start
        stored_ids = sorted(str(p.relative_to(cache.root).with_suffix("")) for p in cache.root.glob("*/*.npz"))
        if stored_ids != ids:
            raise RuntimeError("Cache files differ from training split")
        info["manifest"] = cache.seal()
        info["nan_inf_values"] = 0
        info["verified_clean_max_abs_error"] = 0.0
        info["peak_allocated_GiB_at_last_regeneration"] = torch.cuda.max_memory_allocated()/2**30
        update("complete", len(ids))
        record(cache.root / "build_result.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=Path("SemanticKitti"))
    cli.add_argument("--cache-parent", type=Path, default=DEFAULT_PARENT)
    args = cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    generate(args.dataset.resolve(), args.cache_parent)
