"""E-PN.1g sample-local updates to read-only sparse PointNet caches."""

import math
import time
from pathlib import Path

import numpy as np
import torch

from generate_point_features import load_gzip_torch
from lib.utils.laserscan_Pointnet import build_polar_point_features
from lib.utils.pnonly_rawcp import encoder_precision
from lib.utils.raw_point_copy_paste_e0b import deterministic_labels

SIDE = 512
SIZE = SIDE * SIDE
RADIUS = 51.2


def project_cell_ids(points, device):
    """Use the same FP32 operations/device as build_polar_point_features; -1 is out of range."""
    tensor = torch.from_numpy(points).to(device)
    x, y = tensor[:, 0], tensor[:, 1]
    rho = torch.sqrt(x ** 2 + y ** 2)
    theta = torch.atan2(y, x)
    row = torch.floor(rho / (RADIUS / SIDE)).long().clamp(0, SIDE - 1)
    col = torch.floor((theta + math.pi) / (2.0 * math.pi / SIDE)).long().clamp(0, SIDE - 1)
    ids = torch.where((rho > 0) & (rho < RADIUS), row * SIDE + col, -1)
    return ids.cpu().numpy()


def changed_cell_ids(before, after, before_ids, after_ids):
    """Exact comparison, retaining the within-cell accumulation order and duplicate rows."""
    old_valid, new_valid = before_ids >= 0, after_ids >= 0
    old_ids, new_ids = before_ids[old_valid], after_ids[new_valid]
    old_count = np.bincount(old_ids, minlength=SIZE)
    new_count = np.bincount(new_ids, minlength=SIZE)
    changed = old_count != new_count

    # Stable ordering groups points per cell. Excluding unequal-sized groups makes
    # every remaining row pair belong to the same cell, even after deletion.
    old_pos = np.flatnonzero(old_valid)[~changed[old_ids]]
    new_pos = np.flatnonzero(new_valid)[~changed[new_ids]]
    old_pos = old_pos[np.argsort(before_ids[old_pos], kind="stable")]
    new_pos = new_pos[np.argsort(after_ids[new_pos], kind="stable")]
    diff = np.any(before[old_pos].view(np.uint32) != after[new_pos].view(np.uint32), axis=1)
    changed[after_ids[new_pos[diff]]] = True
    return np.flatnonzero(changed)


def load_sparse(root, scan_id):
    sequence, frame = scan_id.split("/")
    path = Path(root) / "sequences" / sequence / "pointnet_16ch" / (frame + ".pt")
    cache = load_gzip_torch(path)
    ids, values = cache["cell_ids"], cache["features"]
    if ((cache["H"], cache["W"], cache["max_radius"], cache["feature_dim"]) != (SIDE, SIDE, RADIUS, 16)
            or ids.dtype != torch.int64 or ids.ndim != 1 or values.shape != (len(ids), 16)
            or values.dtype != torch.float16 or not torch.isfinite(values).all()):
        raise ValueError(f"Invalid FP16 PointNet cache: {path}")
    return ids, values


def assemble_metadata(points, packed, mapping, paste_points, ids, occupied, inverse):
    valid = ids >= 0
    label = deterministic_labels(occupied, inverse, packed[valid], mapping)
    mask = torch.zeros(1, SIZE)
    mask[0, occupied] = 1
    max_z = np.full(len(occupied), -np.inf, dtype=np.float32)
    np.maximum.at(max_z, inverse, points[valid, 2])
    height = torch.zeros(SIZE)
    height[occupied] = torch.from_numpy(max_z)
    height = (height.half().float().clamp_(-5, 15) - 1.) / 5.
    paste = torch.zeros_like(mask)
    if paste_points is not None:
        paste[0, ids[valid & np.asarray(paste_points, dtype=bool)]] = 1
    return mask.reshape(1, SIDE, SIDE), label, height.reshape(SIDE, SIDE), paste.reshape(1, SIDE, SIDE)


@torch.no_grad()
def regenerate_partial(sample, encoder, learning_map, dataset_root):
    """Return the five pre-augmentation E-PN.1f tensors and per-scan timing/counts.

    The native placement policy supplies before_points on every successful edit.
    Retain its raw source to handle future deletion/replacement policies as well.
    Labels, height and occupancy always come from the final raw scan.
    """
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("PointNet encoder must be frozen and in eval mode")
    device = next(encoder.parameters()).device
    points = np.asarray(sample["points"], dtype=np.float32)
    original = sample.get("before_points")
    if original is None and (sample.get("placement") or sample.get("stats", {}).get("successful_scans")):
        raise ValueError("Successful placement missing original points for cache comparison")
    if original is not None:
        original = np.asarray(original, dtype=np.float32)
    if len(sample["packed"]) != len(points):
        raise ValueError("Point and packed label counts differ")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    cache_ids, cache_values = load_sparse(dataset_root, sample["scan_id"])
    after_cache = time.perf_counter()
    with encoder_precision():
        ids = project_cell_ids(points, device)
        valid = ids >= 0
        occupied, inverse = np.unique(ids[valid], return_inverse=True)
        projection_seconds = time.perf_counter() - after_cache
        if original is None:
            changed = np.empty(0, dtype=np.int64)
            original_cells = occupied
        else:
            # Native Copy-Paste retains a byte-identical prefix. Verify it before
            # reusing the projection; the general path also handles point replacement.
            appended = len(points) >= len(original) and np.array_equal(
                original.view(np.uint32), points[:len(original)].view(np.uint32))
            if appended:
                old_ids = ids[:len(original)]
                tail = ids[len(original):]
                changed = np.unique(tail[tail >= 0])
            else:
                project_start = time.perf_counter()
                old_ids = project_cell_ids(original, device)
                projection_seconds += time.perf_counter() - project_start
                changed = changed_cell_ids(original, points, old_ids, ids)
            original_cells = np.unique(old_ids[old_ids >= 0])
        if not np.array_equal(cache_ids.numpy(), original_cells):
            raise ValueError(f"Original sparse cache occupancy differs from raw scan {sample['scan_id']}")
        affected = np.zeros(SIZE, dtype=bool)
        affected[changed] = True
        selected = np.zeros(len(points), dtype=bool)
        selected[valid] = affected[ids[valid]]
        changed_detection_seconds = time.perf_counter() - after_cache - projection_seconds
        encode_start = time.perf_counter()
        if selected.any():
            # Includes every final target and donor point in each affected cell.
            subset = torch.from_numpy(points[selected]).to(device)
            features, cells, inv = build_polar_point_features(subset)
            if not np.array_equal(cells.cpu().numpy(), occupied[affected[occupied]]):
                raise ValueError(f"Subset projection differs from full projection: {sample['scan_id']}")
            encoded = encoder(features, inv).half().cpu()
        pointnet_seconds = time.perf_counter() - encode_start

    # New CPU tensors are owned exclusively by this sample. Deleted cells remain zero.
    dense = torch.zeros(16, SIZE)
    reusable = ~affected[cache_ids.numpy()]
    dense[:, cache_ids[reusable]] = cache_values[reusable].float().T
    if selected.any():
        dense[:, cells.cpu()] = encoded.float().T
    mask, label, height, paste = assemble_metadata(
        points, sample["packed"], learning_map, sample.get("paste_points"), ids, occupied, inverse)
    timings = dict(cache_seconds=after_cache - start, projection_seconds=projection_seconds,
                   changed_detection_seconds=changed_detection_seconds, pointnet_seconds=pointnet_seconds,
                   total_seconds=time.perf_counter() - start, changed_cells=len(changed),
                   recomputed_cells=int(affected[occupied].sum()), observed_cells=len(occupied),
                   cached_reused_cells=int(reusable.sum()), full_fallbacks=0)
    return (dense.reshape(16, SIDE, SIDE), mask, label, height, paste), timings
