"""Paired E-PN.1g verification against the unmodified E-PN.1f raw/full path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import time
from unittest.mock import patch

import numpy as np
import torch

from verify_epn1g_cache import MANIFEST, PREFLIGHT, sha256
import train_pointnet_only_rawcp_paper3_9class_e1f as baseline
from trainer_C2_PNOnly_Paper9_E1f import BoundedGradScaler
from lib.utils import pnonly_rawcp
from lib.utils.partial_pointnet_regeneration import regenerate_partial
from lib.utils.raw_point_copy_paste_paper_e1d import grid

# Fixed before the first measurement. Two neighboring FP16 stores can differ by one
# spacing; near cancellation, allow 2e-5 FP32 absolute arithmetic variation. The
# two population limits catch a systematic shift that per-value rounding may hide.
FEATURE_MEAN_LIMIT = 2e-6
FEATURE_FRACTION_LIMIT = 0.002
FP32_LIMITS = dict(max_abs=0.05, mean_abs=0.0005, loss_abs=0.0001, labeled_argmax_fraction=0.001)
# BF16's 7-bit significand amplifies sparse input differences across deep layers.
# Bound mean logit change against per-frame RMS, label decisions, and mixed loss.
BF16_LIMITS = dict(mean_abs_over_rms=0.01, loss_abs=0.002, labeled_argmax_fraction=0.005)
CHECKPOINT = baseline.RUN / "best_val.path"
SOURCES = [Path(p) for p in (
    "verify_epn1g_cache.py", "verify_epn1g_regeneration.py", "generate_point_features.py",
    "lib/utils/laserscan_Pointnet.py", "lib/utils/pnonly_rawcp.py", "lib/utils/partial_pointnet_regeneration.py",
    "lib/utils/raw_point_copy_paste_e0b.py", "lib/utils/raw_point_copy_paste_e1e.py",
    "lib/utils/raw_point_copy_paste_paper_e1d.py", "lib/models/SJNet3_C2_PointNetOnly.py",
    "lib/models/SJNet3_PointNet.py")]


def validation_identity(dataset_root, preflight_path=PREFLIGHT):
    directory = Path(preflight_path)
    return dict(dataset=str(Path(dataset_root).resolve()), manifest_sha256=sha256(directory / MANIFEST),
                encoder_sha256=sha256(pnonly_rawcp.ENCODER), verification_ema_sha256=sha256(CHECKPOINT),
                sources={str(p): sha256(p) for p in SOURCES})


def save(directory, report):
    path = directory / "equivalence.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sync():
    torch.cuda.synchronize()


def inputs(t, sample, root, mode):
    sync()
    start = time.perf_counter()
    if mode == "partial":
        values, stats = regenerate_partial(sample, t.encoder, t.DATA["learning_map"], root)
    else:
        times = {}
        original = pnonly_rawcp.regenerate_hybrid

        def capture(*args):
            r = original(*args)
            times.update(r["timing"])
            return r

        with patch.object(pnonly_rawcp, "regenerate_hybrid", capture):
            values = pnonly_rawcp.regenerate(sample, t.encoder, t.DATA["learning_map"])
        cells = int(values[1].sum())
        stats = dict(cache_seconds=0., changed_detection_seconds=0.,
                     projection_seconds=times["preprocessing_seconds"],
                     pointnet_seconds=times["pointnet_forward_seconds"], recomputed_cells=cells,
                     observed_cells=cells, cached_reused_cells=0, full_fallbacks=0)
    stats["total_seconds"] = time.perf_counter() - start
    started = time.perf_counter()
    augmented = pnonly_rawcp.augment(values, sample["augmentation_seed"])[0]
    stats["augmentation_seconds"] = time.perf_counter() - started
    stats["data_seconds"] = (stats["total_seconds"] + stats["augmentation_seconds"]
                             + sample["stats"]["worker_seconds"] + sample["cp_seconds"])
    return values, stats, augmented


def native(t, index):
    s = t.raw[index]
    sync()
    start = time.perf_counter()
    t.prepare(s)
    sync()
    s["cp_seconds"] = time.perf_counter() - start
    return s


def cases(t):
    by_seq = {}
    for i, p in enumerate(t.raw.files):
        by_seq.setdefault(p.parent.parent.name, []).append(i)
    # Unedited cache-to-raw reference, one frame in each train sequence.
    for indices in by_seq.values():
        s = t.raw[indices[0]]
        yield "original", dict(s, cp_seconds=0.), np.empty(0, np.int64)
    # A fixed sample for timing. Keep the natural Bernoulli probability including OFF.
    rng = np.random.default_rng(4125)
    chosen = [int(rng.choice(v)) for v in by_seq.values() for _ in range(2)]
    covered = set()
    for i in chosen + [int(i) for i in rng.choice(len(t.raw), 96, replace=False)]:
        timed = i in chosen
        s = native(t, i)
        original = s["before_points"]
        tags = set()
        if original is None:
            expected = np.empty(0, np.int64)
            tags.add("off" if not s["stats"]["attempted_scans"] else "failed_placement")
        else:
            n = len(original)
            assert np.array_equal(s["points"][:n], original)
            # Independent IDs from the same original Full projection operator, with
            # full cloud context, then select donor rows by their construction.
            with pnonly_rawcp.encoder_precision():
                cells, inv, ok = grid(s["points"], t.device)
            ids = cells[inv]
            final_rows = np.flatnonzero(ok)
            expected = np.unique(ids[final_rows >= n])
            old_ids = np.unique(ids[final_rows < n])
            tags.add("success")
            if len(s["placement"]) > 1:
                tags.add("multiple")
            if np.setdiff1d(expected, old_ids).size:
                tags.add("new_cell")
            if np.intersect1d(expected, old_ids).size:
                tags.add("existing_cell")
            if any(p["blocked_cells"] for p in s["placement"]):
                tags.add("occluded_donor_cells")
        covered |= tags
        if timed or tags:
            yield "native" if timed else "additional_native", dict(s, tags=sorted(tags)), expected
        if i == chosen[-1] or not timed:
            required = {"off", "success", "multiple", "new_cell", "existing_cell", "occluded_donor_cells"}
            if required <= covered:
                break
    if not required <= covered:
        raise RuntimeError(f"Uncovered native CP cases: {required - covered}")

    # Native CP rejects occluded donor cells without deleting target returns.
    # These explicit edits of a real scan exercise deletion/replacement independently.
    s = t.raw[chosen[0]]
    old = s["points"]
    with pnonly_rawcp.encoder_precision():
        cells, inv, valid = grid(old, t.device)
    source_rows = np.flatnonzero(valid)
    ids = cells[inv]
    candidates = cells[np.bincount(inv) >= 3]
    emptied, thinned, modified = candidates[len(candidates)//2:len(candidates)//2+3]
    keep = np.ones(len(old), bool)
    keep[source_rows[ids == emptied]] = False
    keep[source_rows[ids == thinned][0]] = False
    updated = old.copy()
    row = source_rows[ids == modified][0]
    updated[row, 3] = 0.25 if old[row, 3] != 0.25 else 0.75
    yield "controlled_real_deletion_and_remission", dict(
        s, points=updated[keep], before_points=old, packed=s["packed"][keep], cp_seconds=0.,
        tags=["emptied_cell", "partial_target_removal", "same_count_remission"]), np.array([emptied, thinned, modified])


def diff_values(full, partial, mask):
    a, b = full[:, mask], partial[:, mask]
    err = (a-b).abs()
    value = a.abs().half()
    one_ulp = torch.nextafter(value, torch.full_like(value, float("inf"))).float() - value.float()
    bad = err > torch.maximum(one_ulp, torch.full_like(a, 2e-5))
    changed = (err > 0)
    return dict(max_abs=float(err.max()), mean_abs_occupied=float(err.mean()),
                mean_abs_dense=float(err.sum()/full.numel()),
                different_cells=int(changed.any(0).sum()), different_values=int(changed.sum()),
                observed_values=a.numel(), different_value_fraction=float(changed.float().mean()),
                outside_fp16_bound=int(bad.sum()), outside_fp16_bound_cells=int(bad.any(0).sum()))


def collate(values, device):
    point, mask, labels, _, paste = [torch.stack(x).to(device) for x in zip(*values)]
    return torch.cat([point, mask], 1), mask, labels, paste


@torch.no_grad()
def predict(t, values, bf16):
    x, mask, label, paste = collate([values], t.device)
    boundary = t._compute_boundary_gt(label) * mask
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        out = t.ema_model(x)
        loss = float(t._mix_losses(out, label, boundary, mask, paste_mask=paste))
    return out["logits"][0].float().cpu(), loss


def outputs(t, a, b, bf16):
    logits, loss = predict(t, a, bf16)
    other, other_loss = predict(t, b, bf16)
    d = (other - logits).abs()
    valid = a[2] != 0
    frac = float((logits.argmax(0)[valid] != other.argmax(0)[valid]).float().mean())
    metrics = dict(max_abs=float(d.max()), mean_abs=float(d.mean()), different_cells=int(d.ne(0).any(0).sum()),
                   mean_abs_over_rms=float(d.mean()/logits.square().mean().sqrt()),
                   labeled_argmax_fraction=frac, full_loss=loss, partial_loss=other_loss,
                   loss_abs=abs(loss-other_loss))
    limits = BF16_LIMITS if bf16 else FP32_LIMITS
    metrics["passed"] = all(metrics[k] <= v for k, v in limits.items())
    return metrics


def file_hashes(root, sample):
    seq, frame = sample["scan_id"].split("/")
    base = root / "sequences" / seq
    return {name: sha256(base / name / (frame + ext)) for name, ext in (
        ("pointnet_16ch", ".pt"), ("velodyne", ".bin"), ("labels", ".label"))}


def timed_training(t, batches):
    # Replay both arms from identical model, EMA, optimizer initialization and RNG.
    # Warm up allocator/kernels on the first batch in each arm; discard that timing.
    t.model.train()
    seed_state = {k:v.detach().cpu().clone() for k, v in t.model.state_dict().items()}
    rows = []
    for mode in ("full", "partial"):
        t.model.load_state_dict(seed_state)
        t.ema_model.load_state_dict(seed_state)
        t.optimizer.state.clear()
        t.scaler = BoundedGradScaler("cuda")
        for j, pair in enumerate([batches[0], *batches]):
            x, mask, labels, paste = collate([r[mode] for r in pair], t.device)
            torch.manual_seed(j)
            torch.cuda.reset_peak_memory_stats()
            sync()
            start = time.perf_counter()
            boundary = t._compute_boundary_gt(labels)*mask
            t.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs = t.model(x)
                loss = t._mix_losses(outs, labels, boundary, mask, paste_mask=paste)
            t.scaler.scale(loss).backward()
            t.scaler.unscale_(t.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(t.model.parameters(), 5.)
            t.scaler.step(t.optimizer)
            t.scaler.update()
            t._update_ema()
            sync()
            seconds = time.perf_counter()-start
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                raise ValueError("Nonfinite gradients/loss in paired timing")
            if j:
                rows.append(dict(mode=mode, scans=[r["scan"] for r in pair], step_seconds=seconds,
                                 data_plus_step_seconds=seconds + sum(r["times"][mode]["data_seconds"] for r in pair),
                                 peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                                 peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                                 loss=float(loss.detach()), grad_norm=float(norm)))
            del outs, loss, labels, paste, boundary, x, mask
    return rows


def main(root, directory):
    root = root.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the cache generator's cell boundaries")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    arch, data = baseline.recipe()
    t = baseline.make(directory, arch, data, str(root), {})
    t.batch_index = 0
    state = torch.load(CHECKPOINT, mmap=True, map_location="cpu", weights_only=True)
    t.ema_model.load_state_dict(state["model_ema"])
    t.ema_model.eval()
    id_before = validation_identity(root, directory)
    report = dict(passed=False, identity=id_before, gpu=torch.cuda.get_device_name(),
                  reference_ema_epoch=state["epoch"], reference_run="E-PN.1f (verification only)",
                  fp32_limits=FP32_LIMITS, bf16_limits=BF16_LIMITS,
                  feature_limits=dict(per_value="max(1 adjacent FP16 spacing, 2e-5)",
                                      mean_occupied=FEATURE_MEAN_LIMIT, changed_value_fraction=FEATURE_FRACTION_LIMIT),
                  cache_schema=dict(feature_dtype="float16", ids="int64", grid=[512,512], max_radius=51.2,
                                    encoder_digest_embedded=False),
                  samples=[], track="20 fixed train scans for timing; clean scan for every train sequence")
    del state
    cases_seen = set()
    training = []
    sample_hashes = {}
    warm = next(cases(t))[1]
    for mode in ("full","partial"):
        inputs(t,warm,root,mode)
    for j, (kind,s,expected) in enumerate(cases(t)):
        scan = s["scan_id"]
        print(f"[{j}] {kind} {scan}", flush=True)
        h = file_hashes(root,s)
        sample_hashes[scan] = h
        # Cache decompression, dataloading, sorting and allocators run in the same
        # process. Alternate measurement order to reduce systematic warm-cache bias.
        modes = ("full","partial") if j % 2 == 0 else ("partial","full")
        gen = {mode:inputs(t,s,root,mode) for mode in modes}
        a, ft, aug_a = gen["full"]
        b, pt, aug_b = gen["partial"]
        mask = a[1][0].bool()
        feat = diff_values(a[0], b[0], mask)
        metadata = {name:int(torch.count_nonzero(x!=y)) for name,x,y in zip(
            ("mask","label","height","paste_mask"), a[1:],b[1:])}
        metadata["empty_nonzero_features"] = int(b[0][:,~mask].count_nonzero())
        observed = np.flatnonzero(mask.numpy().ravel())
        expected_encode = np.intersect1d(observed, expected)
        structural = (pt["changed_cells"]==len(expected) and pt["recomputed_cells"]==len(expected_encode)
                      and pt["recomputed_cells"]+pt["cached_reused_cells"]==len(observed)
                      and pt["observed_cells"]==len(observed) and pt["full_fallbacks"]==0)
        row = dict(scan=scan, case=kind, tags=s.get("tags",[]), files=h, objects=len(s["placement"] or []),
                   sha256_post_cp_raw=hashlib.sha256(s["points"].tobytes()).hexdigest(),
                   sha256_post_cp_labels=hashlib.sha256(s["packed"].tobytes()).hexdigest(),
                   raw_cp_seconds=s["cp_seconds"], raw_read_seconds=s["stats"]["worker_seconds"],
                   full=ft, partial=pt, features=feat, metadata=metadata, expected_changed_cells=len(expected),
                   changed_cell_counts_passed=structural, cache_reuse=pt["cached_reused_cells"]/len(observed))
        if kind=="native" and len(training)<6:
            training.append(dict(scan=scan, full=aug_a, partial=aug_b, times=dict(full=ft,partial=pt)))
        # Run end-to-end output checks on every original, natural, and stress sample.
        # FP32 avoids BF16 ambiguity; the second comparison uses production AMP.
        row["logits_fp32"] = outputs(t,aug_a,aug_b,False)
        row["logits_bf16"] = outputs(t,aug_a,aug_b,True)
        row["passed"] = (structural and not any(metadata.values()) and not feat["outside_fp16_bound"]
                         and feat["mean_abs_occupied"] <= FEATURE_MEAN_LIMIT
                         and feat["different_value_fraction"] <= FEATURE_FRACTION_LIMIT
                         and row["logits_fp32"]["passed"] and row["logits_bf16"]["passed"])
        report["samples"].append(row)
        cases_seen.update(row["tags"])
        save(directory, report)
    steps = timed_training(t, [training[i:i+2] for i in range(0,len(training),2)])
    report["paired_steps"] = steps
    timed = [r for r in report["samples"] if r["case"]=="native"]
    report["summary"] = {}
    for mode in ("full", "partial"):
        recs = [r[mode] for r in timed]
        times = ["cache_seconds","projection_seconds","changed_detection_seconds","pointnet_seconds","total_seconds",
                 "augmentation_seconds","data_seconds"]
        sub = [r for r in steps if r["mode"]==mode]
        report["summary"][mode] = dict(
            mean_seconds={k:mean(r[k] for r in recs) for k in times}, mean_raw_cp_seconds=mean(r["raw_cp_seconds"] for r in timed),
            mean_training_step_seconds=mean(r["step_seconds"] for r in sub), median_training_step_seconds=median(r["step_seconds"] for r in sub),
            mean_data_plus_step_seconds=mean(r["data_plus_step_seconds"] for r in sub),
            peak_allocated_GiB=max(r["peak_allocated_GiB"] for r in sub), peak_reserved_GiB=max(r["peak_reserved_GiB"] for r in sub),
            recomputed_cells=sum(r["recomputed_cells"] for r in recs), observed_cells=sum(r["observed_cells"] for r in recs),
            reused_cells=sum(r["cached_reused_cells"] for r in recs), full_fallbacks=sum(r["full_fallbacks"] for r in recs))
    protected = all(file_hashes(root,dict(scan_id=k))==h for k,h in sample_hashes.items())
    report.update(protected_sample_files=protected, cache_manifest_entries=sum(1 for _ in (directory/MANIFEST).open()),
                  coverage=sorted(cases_seen), passed=all(r["passed"] for r in report["samples"]) and protected
                  and id_before==validation_identity(root,directory))
    save(directory,report)
    t.writer.close()
    print(json.dumps(dict(passed=report["passed"],summary=report["summary"]),indent=2),flush=True)
    if not report["passed"]:
        raise SystemExit("Full/partial equivalence gate failed; inspect equivalence.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",type=Path,default=Path("SemanticKitti"))
    cli.add_argument("--preflight",type=Path,default=PREFLIGHT)
    args=cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    main(args.dataset,args.preflight)
