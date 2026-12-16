"""Trace the pre-registered feature tolerance exceptions on the original GPU pipeline."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import train_pointnet_only_rawcp_paper3_9class_e1f as baseline
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti
from lib.utils import pnonly_rawcp
from lib.utils.laserscan_Pointnet import build_polar_point_features
from lib.utils.partial_pointnet_regeneration import load_sparse, regenerate_partial
from lib.utils.raw_point_copy_paste_e1e import CombinedDonors, augment
from verify_epn1g_cache import PREFLIGHT, sha256


def digest_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def project_encode(points, encoder, deterministic):
    torch.use_deterministic_algorithms(deterministic)
    x, cells, inv = build_polar_point_features(torch.from_numpy(points).cuda())
    values = encoder(x, inv).cpu()
    return x, cells, inv, values


def summary(values):
    return dict(min=min(values), max=max(values), unique=sorted(set(values)))


@torch.no_grad()
def diagnose():
    root = Path("SemanticKitti")
    eq = PREFLIGHT / "equivalence.json"
    prior = json.loads(eq.read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    arch, data = baseline.recipe()
    cp = arch["raw_copy_paste"]
    dataset = SemanticKitti(root, data, cp, enabled=False)
    donors = CombinedDonors(dataset.database, cp["new_database"])
    encoder = pnonly_rawcp.frozen("cuda")
    indexes = {f"{p.parent.parent.name}/{p.stem}": i for i, p in enumerate(dataset.files)}
    assert sha256(pnonly_rawcp.ENCODER) == prior["identity"]["encoder_sha256"]
    records = []
    for row in prior["samples"]:
        n_bad = row["features"]["outside_fp16_bound"]
        if not n_bad:
            continue
        scan = row["scan"]
        s = dataset[indexes[scan]]
        original = s["points"].copy()
        if row["case"] == "native":
            with pnonly_rawcp.encoder_precision():
                augment(s, donors, data["learning_map"], cp, torch.device("cuda"))
        points = s["points"]
        assert digest_array(points) == row["sha256_post_cp_raw"]
        assert digest_array(s["packed"]) == row["sha256_post_cp_labels"]
        cache_ids, stored = load_sparse(root, scan)
        seq, frame = scan.split("/")
        cache_file = root / "sequences" / seq / "pointnet_16ch" / (frame + ".pt")
        assert sha256(cache_file) == row["files"]["pointnet_16ch"]
        x_post, post_ids, post_inv, post = project_encode(points, encoder, True)
        partial, _ = regenerate_partial(s, encoder, data["learning_map"], root)
        actual = partial[0].flatten(1)[:, post_ids.cpu()].T.contiguous()
        a = post.half().float()
        err = (a - actual).abs()
        half = a.abs().half()
        bounds = torch.maximum(torch.nextafter(half, torch.full_like(half, float("inf"))).float()-half.float(),
                               torch.full_like(a, 2e-5))
        exceptions = (err > bounds).nonzero().tolist()
        assert len(exceptions) == n_bad, (scan, n_bad, len(exceptions))
        x_ref, ids, inv, ref = project_encode(original, encoder, True)
        assert torch.equal(ids.cpu(), cache_ids)
        changed = set()
        if len(points) > len(original):
            rho = torch.linalg.vector_norm(torch.from_numpy(points).cuda()[:, :2], dim=1)
            # Whole-cloud generator computes sqrt(x**2+y**2) for the validity decision.
            xyz = torch.from_numpy(points).cuda()
            r = torch.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
            valid = ((r > 0) & (r < 51.2)).cpu().numpy()
            changed = set(post_ids[post_inv].cpu().numpy()[s["paste_points"][valid]].tolist())
        base = []
        for post_idx, ch in exceptions:
            cell = int(post_ids[post_idx])
            i = int(torch.searchsorted(cache_ids, cell))
            assert cell == int(cache_ids[i])
            members = (inv == i).nonzero().flatten()
            post_members = (post_inv == post_idx).nonzero().flatten()
            cell_x = x_ref[members].cpu()
            assert len(members) == len(post_members)
            base.append(dict(scan=scan, kind=row["case"], objects=row["objects"], channel=ch,
                             cell=cell, radial=cell//512, azimuth=cell%512, original_points=len(members),
                             cell_changed_by_cp=cell in changed, stored_fp16=float(stored[i, ch]),
                             partial_fp16=float(actual[post_idx,ch]), full_post_fp32=float(post[post_idx,ch]),
                             full_post_fp16=float(a[post_idx,ch]), full_original_det_fp32=float(ref[i,ch]),
                             post_vs_original_point_input_max_abs=float((cell_x-x_post[post_members].cpu()).abs().max()),
                             absolute_error=float(err[post_idx,ch]), original_gate_bound=float(bounds[post_idx,ch]),
                             deterministic_repeats=[], generator_repeats=[], atomic_project_deterministic_encode=[],
                             deterministic_project_generator_encode=[], max_point_input_diff=[]))
        # Original CLI uses PyTorch default nondeterministic mode. Compare against
        # the full deterministic production path and swap projection/encoder modes.
        for k in range(7):
            for mode in (True, False):
                x2, ids2, inv2, out2 = project_encode(original, encoder, mode)
                assert torch.equal(ids2, ids) and torch.equal(inv2, inv)
                for rec in base:
                    cell, ch = rec["cell"], rec["channel"]
                    i = int(torch.searchsorted(cache_ids, cell))
                    rec["deterministic_repeats" if mode else "generator_repeats"].append(float(out2[i,ch]))
                    if not mode:
                        cell_diff = (x2[inv == i] - x_ref[inv == i]).abs().amax(0)
                        rec["max_point_input_diff"].append(cell_diff.cpu().tolist())
                if not mode:
                    torch.use_deterministic_algorithms(True)
                    mixed = encoder(x2, inv).cpu()
                    torch.use_deterministic_algorithms(False)
                    other = encoder(x_ref, inv).cpu()
                    for rec in base:
                        i, ch = int(torch.searchsorted(cache_ids, rec["cell"])), rec["channel"]
                        rec["atomic_project_deterministic_encode"].append(float(mixed[i,ch]))
                        rec["deterministic_project_generator_encode"].append(float(other[i,ch]))
        for rec in base:
            for k in ("deterministic_repeats", "generator_repeats",
                      "deterministic_project_generator_encode", "atomic_project_deterministic_encode"):
                traces = rec[k]
                rec[k] = dict(fp32=summary(traces), fp16=summary(np.float16(traces).astype(float).tolist()),
                              matches_cache_after_rounding=int((np.float16(traces) == rec["stored_fp16"]).sum()),
                              trials=len(traces))
            rec["max_point_input_diff"] = np.asarray(rec["max_point_input_diff"]).max(0).tolist()
            print(scan, rec["cell"], rec["channel"], rec["cell_changed_by_cp"], rec["absolute_error"],
                  rec["generator_repeats"]["matches_cache_after_rounding"], flush=True)
        records.extend(base)
    output = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, torch=torch.__version__,
                  matmul_precision=torch.get_float32_matmul_precision(), equivalence_sha256=sha256(eq),
                  encoder_sha256=sha256(pnonly_rawcp.ENCODER), script_sha256=sha256(Path(__file__)),
                  point_feature_columns=["x_norm","y_norm","z_norm","remission_norm","drho_norm","dtheta_norm","dz_norm"],
                  cases=len(set(x["scan"] for x in records)), outliers=len(records), rows=records)
    path = PREFLIGHT / "feature_outlier_diagnosis.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    diagnose()
