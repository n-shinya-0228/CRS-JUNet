"""Immutable E-PN.1g home bases and lab-style padded dirty-cell reconstruction."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch
from torch.nn.functional import pad

from lib.utils.laserscan_Pointnet import build_polar_point_features
from lib.utils.partial_pointnet_regeneration import SIDE, SIZE, changed_cell_ids, project_cell_ids
from lib.utils.pnonly_rawcp import ENCODER, encoder_precision
from lib.utils.pointnet_copy_paste_e0 import sha256
from lib.utils.raw_point_copy_paste_e0b import deterministic_labels, regenerate_hybrid
from lib.utils.raw_point_copy_paste_e0c import ENCODER_SHA256, TRAIN_SEQUENCES


def raw_digest(points, packed):
    h = hashlib.sha256()
    for v in (points, packed):
        h.update(memoryview(np.ascontiguousarray(v)).cast("B"))
    return h.hexdigest()


def write_immutable(path, writer):
    """Concurrent builders can only publish a complete file, never replace a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp_path, path)
            except FileExistsError:
                pass
            else:
                dirfd = os.open(path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(dirfd)
                finally:
                    os.close(dirfd)
        finally:
            tmp_path.unlink(missing_ok=True)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class ScanCache:
    def __init__(self, parent, dataset_root, mapping, device, create=False):
        self.dataset_root = Path(dataset_root).resolve()
        parent = Path(parent).resolve()
        if parent.is_relative_to(self.dataset_root):
            raise ValueError("A home training cache must be outside the source dataset")
        self.mapping = mapping
        self.device = torch.device(device)
        self.writable = create
        if sha256(ENCODER) != ENCODER_SHA256:
            raise ValueError("PointNet encoder file identity differs")
        source = Path(__file__).resolve().parents[2]
        files = ["lib/utils/epn1g_scan_cache.py", "lib/utils/partial_pointnet_regeneration.py",
                 "generate_point_features.py", "lib/utils/pnonly_rawcp.py", "lib/utils/laserscan_Pointnet.py",
                 "lib/utils/raw_point_copy_paste_e0b.py", "lib/utils/pointnet_copy_paste_e0.py"]
        self.spec = dict(format="E-PN.1g-home-v1", dataset=str(self.dataset_root), encoder=ENCODER_SHA256,
                         sources={p:sha256(source/p) for p in files}, grid=[SIDE,SIDE,51.2],
                         mapping=sorted((int(k),int(v)) for k,v in mapping.items()),
                         inputs="E-PN.1f CUDA FP32 deterministic per-cell dz and FP16 PointNet/height",
                         layout="cells int32, per-raw-row index int32 (-1 invalid), 16ch FP16, max_z FP16, label uint8",
                         torch=str(torch.__version__), cuda=torch.version.cuda, device=self.device.type,
                         cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        if self.device.type == "cuda":
            prop = torch.cuda.get_device_properties(self.device)
            self.spec.update(gpu=prop.name, capability=[prop.major,prop.minor], sm=prop.multi_processor_count)
        spec = canonical(self.spec)
        self.key = hashlib.sha256(spec).hexdigest()
        self.root = parent / self.key
        meta = self.root / "spec.json"
        if create and not meta.exists():
            write_immutable(meta, lambda f:f.write(spec))
        if meta.read_bytes() != spec:
            raise ValueError(f"Private cache specification mismatch: {meta}")

    def path(self, scan_id):
        if not re.fullmatch(r"\d{2}/\d{6}", scan_id) or scan_id[:2] not in TRAIN_SEQUENCES:
            raise ValueError(f"Invalid training scan: {scan_id}")
        return self.root/(scan_id+".npz")

    def load(self, scan_id, points, packed):
        start = time.perf_counter()
        if points.dtype != np.float32 or points.shape != (len(packed), 4) or packed.dtype != np.uint32:
            raise ValueError("Private cache requires original FP32 XYZR and packed uint32 labels")
        expected = raw_digest(points, packed)
        with np.load(self.path(scan_id), allow_pickle=False) as f:
            if (str(f["scan"]), str(f["key"]), str(f["raw_hash"])) != (scan_id, self.key, expected):
                raise ValueError("Stale E-PN.1g base: "+scan_id)
            data = {k:f[k] for k in ("cells","index","values","height","labels")}
        cells, ix, n = data["cells"], data["index"], len(data["cells"])
        if (cells.dtype != np.int32 or cells.shape != (n,) or ix.dtype != np.int32 or ix.shape != (len(points),)
                or data["values"].shape != (n,16) or data["values"].dtype != np.float16
                or data["height"].shape != (n,) or data["height"].dtype != np.float16
                or data["labels"].shape != (n,) or data["labels"].dtype != np.uint8):
            raise ValueError("Invalid private base schema: "+scan_id)
        return dict(data, scan=scan_id, raw_hash=expected, original_points=points, original_packed=packed,
                    read_seconds=time.perf_counter()-start)

    def build(self, scan_id, points, packed, encoder):
        if not self.writable:
            raise PermissionError("Read-only E-PN.1g base")
        path = self.path(scan_id)
        if not path.exists():
            if (self.root/"complete.json").exists():
                raise ValueError("Cannot add records to a sealed generation")
            if torch.device(next(encoder.parameters()).device).type != self.device.type:
                raise ValueError("Encoder device differs from cache specification")
            with encoder_precision(), torch.no_grad():
                full = regenerate_hybrid(points, packed, encoder, self.mapping)
            ids = full["cell_ids"].numpy()
            ix = np.full(len(points), -1, dtype=np.int32)
            ix[full["valid_points"]] = full["point_cell_ids"]
            kwargs = dict(scan=scan_id, key=self.key, raw_hash=raw_digest(points,packed),
                          cells=ids.astype(np.int32), index=ix,
                          values=full["point16"].reshape(16,SIZE)[:,ids].T.half().contiguous().numpy(),
                          height=full["raw7"][0].reshape(-1)[ids].half().numpy(),
                          labels=full["label"].reshape(-1)[ids].byte().numpy())
            write_immutable(path, lambda f:np.savez(f, **kwargs))
        # Validate source and all NPZ member CRCs on resumed and new records.
        return self.load(scan_id, points, packed)

    def _train_scans(self):
        scans = [f"{seq}/{p.stem}" for seq in TRAIN_SEQUENCES for p in
                 sorted((self.dataset_root/"sequences"/seq/"velodyne").glob("*.bin"))]
        if len(scans) != 19130:
            raise ValueError("Expected all 19,130 training scans")
        return sorted(scans)

    def seal(self):
        if not self.writable:
            raise PermissionError("Read-only E-PN.1g base")
        inventory = {s:sha256(self.path(s)) for s in self._train_scans()}
        body = canonical(inventory)
        summary = dict(key=self.key, scans=len(inventory), manifest_sha256=hashlib.sha256(body).hexdigest())
        write_immutable(self.root/"manifest.json", lambda f:f.write(body))
        write_immutable(self.root/"complete.json", lambda f:f.write(canonical(summary)))
        return self.require_complete()

    def require_complete(self):
        meta = json.loads((self.root/"complete.json").read_bytes())
        body = (self.root/"manifest.json").read_bytes()
        files = json.loads(body)
        if (meta != dict(key=self.key, scans=19130, manifest_sha256=hashlib.sha256(body).hexdigest())
                or sorted(files) != self._train_scans()
                or any(sha256(self.path(s)) != h for s,h in files.items())):
            raise ValueError("Invalid or incomplete E-PN.1g training cache generation")
        return meta


def padded_encoder(encoder, features, inverse, cell_count, total_points, total_cells):
    """Lab E.1g row floors select the full-scan GEMM kernels on the RTX 5060 Ti."""
    def padded(x, n):
        return pad(x,(0,0,0,max(0,n-len(x))))
    point = encoder.point_mlp(padded(features, min(total_points,16384)))[:len(features)]
    pooled = point.new_full((cell_count, point.shape[1]), -1e9)
    pooled.scatter_reduce_(0, inverse[:,None].expand_as(point), point, reduce="amax", include_self=True)
    return encoder.cell_mlp(padded(pooled, min(total_cells,8192)))[:cell_count]


@torch.no_grad()
def regenerate_cached(sample, encoder, mapping, base):
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Frozen eval encoder required")
    if base["scan"] != sample["scan_id"]:
        raise ValueError("Base scan identity mismatch")
    points, packed = sample["points"], sample["packed"]
    old, old_packed, old_ix = base["original_points"], base["original_packed"], base["index"]
    if points.dtype != np.float32 or packed.dtype != np.uint32 or points.shape != (len(packed),4):
        raise ValueError("Invalid modified raw sample")
    device = next(encoder.parameters()).device
    start = time.perf_counter()
    appended = len(points)>=len(old) and (points is old or np.array_equal(
        points[:len(old)].view(np.uint32), old.view(np.uint32)))
    labels_prefix = appended and (packed is old_packed or np.array_equal(packed[:len(old)],old_packed))
    with encoder_precision():
        projection_started = time.perf_counter()
        if appended:
            if len(points)>len(old):
                extra_ix = project_cell_ids(points[len(old):], device).astype(np.int32)
                ix = np.concatenate((old_ix,extra_ix))
                dirty = np.unique(extra_ix[extra_ix>=0])
            else:
                ix = old_ix
                dirty = np.empty(0, dtype=np.int32)
        else:
            ix = project_cell_ids(points,device).astype(np.int32)
        projection_seconds = time.perf_counter()-projection_started
        if not appended:
            dirty = changed_cell_ids(old,points,old_ix,ix)
        dirty_map = np.zeros(SIZE+1,dtype=bool)
        dirty_map[dirty] = True
        clean = ~dirty_map[base["cells"]]
        clean_ids = base["cells"][clean].astype(np.int64)
        selected = dirty_map[ix]  # last entry is false for invalid (-1) points
        detect_seconds = time.perf_counter()-start-projection_seconds
        point = torch.zeros(16,SIZE)
        height = torch.zeros(SIZE)
        label = torch.zeros(SIZE,dtype=torch.long)
        mask = torch.zeros(1,SIZE)
        point[:,clean_ids] = torch.from_numpy(base["values"][clean]).float().T
        height[clean_ids] = torch.from_numpy(base["height"][clean]).float()
        label[clean_ids] = torch.from_numpy(base["labels"][clean]).long()
        mask[:,clean_ids] = 1
        encoded_cells = 0
        pointnet_seconds = 0.
        if selected.any():
            subset = points[selected]
            tic = time.perf_counter()
            features, cells, inv = build_polar_point_features(torch.from_numpy(subset).to(device))
            ids, inverse = cells.cpu().numpy(), inv.cpu().numpy()
            projection_seconds += time.perf_counter()-tic
            if not np.array_equal(ids[inverse],ix[selected]):
                raise ValueError("Dirty points do not reproduce the full projection")
            encoded_cells = len(ids)
            tic = time.perf_counter()
            values = padded_encoder(encoder,features,inv,encoded_cells,int((ix>=0).sum()),len(clean_ids)+encoded_cells)
            point[:,ids] = values.cpu().T.half().float()
            pointnet_seconds = time.perf_counter()-tic
            hi = np.full(encoded_cells,-np.inf,dtype=np.float32)
            np.maximum.at(hi,inverse,subset[:,2])
            height[ids] = torch.from_numpy(hi).half().float()
            label[ids] = deterministic_labels(ids,inverse,packed[selected],mapping).flatten()[ids]
            mask[:,ids] = 1
        if not labels_prefix:
            # A non-append edit may relabel untouched geometry. Use the original full label policy.
            valid = ix>=0
            ids, inv = np.unique(ix[valid], return_inverse=True)
            label = deterministic_labels(ids,inv,packed[valid],mapping).flatten()
    paste = torch.zeros_like(mask)
    if sample.get("paste_points") is not None:
        ids = ix[sample["paste_points"]]
        paste[:,np.unique(ids[ids>=0]).astype(np.int64)] = 1
    height = (height.clamp_(-5.,15.)-1.)/5.
    vals = (point.reshape(16,SIDE,SIDE),mask.reshape(1,SIDE,SIDE),label.reshape(SIDE,SIDE),
            height.reshape(SIDE,SIDE),paste.reshape(1,SIDE,SIDE))
    stats = dict(cache_seconds=base["read_seconds"], projection_seconds=projection_seconds,
                 changed_detection_seconds=detect_seconds, pointnet_seconds=pointnet_seconds,
                 total_seconds=base["read_seconds"]+time.perf_counter()-start, changed_cells=len(dirty),
                 recomputed_cells=encoded_cells, observed_cells=len(clean_ids)+encoded_cells,
                 cached_reused_cells=len(clean_ids), full_fallbacks=0)
    return vals, stats
