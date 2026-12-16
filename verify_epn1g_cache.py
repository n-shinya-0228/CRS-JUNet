"""Make a read-only content inventory of the PointNet train/validation caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile


PREFLIGHT = Path("logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1g_bs2_preflight")
MANIFEST = "pointnet_cache.sha256"


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def inventory(root, output):
    paths = []
    counts = {}
    for seq in range(11):
        directory = root / "sequences" / f"{seq:02}"
        cache = sorted((directory / "pointnet_16ch").glob("*.pt"))
        frames = [p.stem for p in cache]
        if not frames or frames != sorted(p.stem for p in (directory / "velodyne").glob("*.bin")):
            raise ValueError(f"Raw/cache file lists differ: {directory}")
        if frames != sorted(p.stem for p in (directory / "labels").glob("*.label")):
            raise ValueError(f"Raw/label file lists differ: {directory}")
        paths.extend(cache)
        counts[f"{seq:02}"] = len(cache)
    if counts["08"] != 4071 or sum(counts.values()) - counts["08"] != 19130:
        raise ValueError(f"Unexpected split sizes: {counts}")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as f:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for path, digest in zip(paths, pool.map(sha256, paths)):
                f.write(f"{digest}  {path.relative_to(root)}\n")
    new = Path(f.name)
    target = output / MANIFEST
    if target.exists():
        if sha256(new) != sha256(target):
            new.unlink()
            raise ValueError("Cache content differs from initial inventory")
        new.unlink()
    else:
        new.replace(target)
    print(json.dumps(dict(files=len(paths), counts=counts, manifest_sha256=sha256(target))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=Path("SemanticKitti"))
    cli.add_argument("--preflight", type=Path, default=PREFLIGHT)
    args = cli.parse_args()
    inventory(args.dataset, args.preflight)
