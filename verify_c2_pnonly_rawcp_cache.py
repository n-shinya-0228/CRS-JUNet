"""Read-only parity check using the original cache generator, without writing any cache."""
import numpy as np
import torch
from pathlib import Path
from generate_point_features import load_gzip_torch
from lib.utils.laserscan_Pointnet import build_polar_point_features
from lib.utils.raw_point_copy_paste_e0c import TRAIN_SEQUENCES
from train_c2_pnonly_rawcp import PRE, config, write
from lib.utils.pnonly_rawcp import frozen, encoder_precision


@torch.inference_mode()
def main():
    _, data = config("cp0")
    root = Path("SemanticKitti/sequences")
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected GPU for cache generator parity")
    enc = frozen("cuda")
    results, total = [], 0
    for seq in TRAIN_SEQUENCES:
        base = root/seq
        scans = sorted((base/"velodyne").glob("*.bin"))
        for scan in scans:
            label = base/"labels"/(scan.stem+".label")
            if label.stat().st_size * 4 != scan.stat().st_size or scan.stat().st_size % 16:
                raise ValueError(f"Missing/truncated raw pair {scan}")
        total += len(scans)
        scan = scans[0]
        cache = load_gzip_torch(base/"pointnet_16ch"/(scan.stem+".pt"))
        raw = torch.from_numpy(np.fromfile(scan, "<f4").reshape(-1,4)).cuda()
        x, ids, inv = build_polar_point_features(raw)
        if not torch.equal(ids.cpu(), cache["cell_ids"]):
            raise RuntimeError("Original generator cell mismatch")
        val = enc(x,inv).half().cpu()
        with encoder_precision():
            xd, ids_d, inv_d = build_polar_point_features(raw)
            det = enc(xd,inv_d).half().cpu()
        saved = cache["features"]
        results.append(dict(scan=f"{seq}/{scan.stem}", cells=len(ids), features=saved.numel(),
                            original_cache_diff=int((val!=saved).sum()),
                            deterministic_cache_diff=int((det!=saved).sum()),
                            original_vs_deterministic=int((det!=val).sum()),
                            deterministic_max_abs=float((det.float()-saved.float()).abs().max())))
    if total!=19130:
        raise ValueError("Incomplete train split")
    write(PRE/"generator_parity.json",dict(scans_with_aligned_raw_labels=total,
                                          checked_train_sequences=data["split"]["train"], samples=results))


if __name__=="__main__":
    main()
