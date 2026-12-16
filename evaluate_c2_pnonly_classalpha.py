"""Read-only sequence 08 evaluation of the four C.2-PNOnly fixed-alpha modes."""
import argparse
from contextlib import contextmanager
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import SequentialSampler
import yaml
from loguru import logger

from eval_c2_pointnetonly_soft import ALPHA_TABLE, CLASS_NAMES, load_best
from train_pointnet_c2_pnonly import Trainer, iouEval
from trainer_C2_PointNetOnly import SMALL_CLASSES

RUN = Path("logs/SJNet3_C2_PointNetOnly_CP0_bs2")
OUT = Path("logs/SJNet3_C2_PointNetOnly_ClassAlpha_Eval")
MODES = ("Global1.0", "Global1.2", "Hard", "Soft")
TOL = dict(miou=5e-5, accuracy=5e-5, small_miou=5e-5, loss=1e-4)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(state):
    h = hashlib.sha256()
    for name, v in sorted(state.items()):
        h.update(name.encode())
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source():
    arch, data = (yaml.safe_load((RUN / f).read_text()) for f in ("arch_cfg.yaml", "data_cfg.yaml"))
    state = load_best(RUN / "best_val.path", arch, data)
    rows = [json.loads(s) for s in (RUN / "validation_metrics.jsonl").read_text().splitlines()]
    ref, = [r for r in rows if r["epoch"] == 16]
    if (state["epoch"] != 16 or abs(state["best_val_iou"] - .479855) > 5e-7 or
            abs(state["best_val_iou"] - ref["miou"]) > 1e-12 or not arch["train"].get("use_ema", True)
            or arch["train"]["batch_size"] != 2 or arch["train"]["copy_paste_prob"] != 0):
        raise ValueError("Not the requested epoch-16 best validation checkpoint")
    sha = digest(state["model_ema"])
    if sha != digest(state["model"]):
        raise ValueError("The best checkpoint's model is not its validation EMA")
    return arch, data, ref, state["model_ema"], dict(
        checkpoint=str(RUN / "best_val.path"), epoch=16, best_val_iou=state["best_val_iou"],
        keys=sorted(state), selected="model_ema", state_sha256=sha)


def alpha_map(logits, mask, hard):
    table = logits.new_tensor(ALPHA_TABLE, dtype=torch.float32)
    if hard:
        a = table[logits.argmax(1)].unsqueeze(1)
    else:
        a = (logits.float().softmax(1) * table.view(1, -1, 1, 1)).sum(1, keepdim=True)
    return torch.where(mask.bool(), a, 1.2)


def predictions(model, x, baseline, clock):
    if baseline:
        with clock("Global1.0"):
            out = model(x)
        yield "Global1.0", out, None
        return
    with clock("Global1.2"):
        out = model.inference_alpha(x, 1.2)
    raw = out["logits"]
    yield "Global1.2", out, None
    del out
    for mode in MODES[2:]:
        with clock(mode):
            a = alpha_map(raw, x[:, 16:17], mode == "Hard")
            out = model.inference_alpha(x, a)
        yield mode, out, a
        del a, out


def final_pred(raw, height):
    low = height * 5.0 + 1.0 < -.8
    p = raw.argmax(1)
    p[(p == 7) & low] = 2
    p[(p == 8) & low] = 3
    return p


class Observed:
    def __init__(self):
        self.conf = np.zeros((20, 20), dtype=np.int64)  # raw Stage1, rows GT
        self.values = {m: dict(sums=np.zeros(20), wrong=np.zeros(20), sq=0.,
                               low=np.inf, high=-np.inf) for m in MODES[2:]}

    def add_stage1(self, gt, pred):
        self.conf += np.bincount(20 * gt + pred, minlength=400).reshape(20, 20)

    def add_map(self, mode, gt, pred, values):
        if not len(gt):
            return
        a = values.astype(np.float64)
        v = self.values[mode]
        v["sums"] += np.bincount(gt, a, minlength=20)
        bad = gt != pred
        v["wrong"] += np.bincount(gt[bad], a[bad], minlength=20)
        v["sq"] += np.square(a).sum()
        v["low"], v["high"] = min(v["low"], a.min()), max(v["high"], a.max())

    def result(self):
        counts = self.conf.sum(1)
        wrong = counts - self.conf.diagonal()
        rows, dist = [], {}
        for m, v in self.values.items():
            mean = v["sums"].sum() / counts.sum()
            dist[m] = dict(observed=int(counts.sum()), mean=mean,
                           std=np.sqrt(max(0., v["sq"] / counts.sum() - mean**2)),
                           min=v["low"], max=v["high"])
        for i, name in enumerate(CLASS_NAMES):
            row = dict(id=i, name=name, target=ALPHA_TABLE[i], observed=int(counts[i]),
                       misclassified=int(wrong[i]),
                       stage1_recall=float(self.conf[i, i]/counts[i]) if counts[i] else None)
            for m, v in self.values.items():
                row[m+"_mean"] = v["sums"][i]/counts[i] if counts[i] else None
                row[m+"_wrong_mean"] = v["wrong"][i]/wrong[i] if wrong[i] else None
            rows.append(row)
        return dict(stage1_gt_by_pred=self.conf.tolist(), distribution=dist, gt_classes=rows)


@torch.inference_mode()
def evaluate(t, baseline, limit):
    modes = MODES[:1] if baseline else MODES[1:]
    obs = Observed()
    ev = {m: iouEval(20, t.device, [0]) for m in modes}
    losses, seconds, peaks = ({m: 0. for m in modes} for _ in range(3))
    reserved = peaks.copy()
    scoring = losses.copy()
    manifest = hashlib.sha256()
    n = 0

    @contextmanager
    def clock(m, metric=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        yield
        torch.cuda.synchronize()
        (scoring if metric else seconds)[m] += time.perf_counter() - tic
        peaks[m] = max(peaks[m], torch.cuda.max_memory_allocated())
        reserved[m] = max(reserved[m], torch.cuda.max_memory_reserved())

    start = time.perf_counter()
    for batch in islice(t.parser.get_valid_set(), limit):
        point, mask, labels = batch[:3]
        if point.shape[1:] != (16, 512, 512) or batch[14].count_nonzero():
            raise ValueError("Unexpected PointNet input or nonempty paste mask")
        ids = [f"{s}/{f}" for s, f in zip(batch[4], batch[5])]
        if ids != [f"08/{i:06d}.label" for i in range(n, n + len(ids))]:
            raise ValueError("Sequence or frame order mismatch")
        manifest.update(("\n".join(ids) + "\n").encode())
        mask = mask.to(t.device)
        x = torch.cat((point.to(t.device), mask), 1)
        y, height = labels.to(t.device), batch[8].to(t.device)
        boundary = t._compute_boundary_gt(y) * mask
        if not baseline:
            occupied = batch[1][:, 0].numpy().astype(bool)
            gt = labels.numpy()[occupied]
        for m, out, a in predictions(t.model, x, baseline, clock):
            with clock(m, metric=True):
                logits = out["logits"]
                if logits.shape != (len(ids), 20, 512, 512) or logits.dtype != torch.float32:
                    raise ValueError("Unexpected logits")
                loss = t._mix_losses(out, y, boundary, mask, paste_mask=None).item()
                if not np.isfinite(loss):
                    raise ValueError(f"Nonfinite loss: {m}, {ids}")
                losses[m] += loss * len(ids)
                ev[m].addBatch(final_pred(logits, height), y)
            if m == "Global1.2":
                raw_pred = logits.argmax(1).cpu().numpy()[occupied]
                obs.add_stage1(gt, raw_pred)
            if a is not None:
                obs.add_map(m, gt, raw_pred, a[:, 0].cpu().numpy()[occupied])
            del out, a, logits
        n += len(ids)
        if n % 512 == 0:
            logger.info("{} {}/4071", modes, n)
    elapsed = time.perf_counter() - start
    if limit is None and n != 4071:
        raise ValueError(f"Expected 4071 frames, got {n}")
    stats = {}
    for m, e in ev.items():
        miou, cls = e.getIoU()
        shared = m in MODES[2:]
        forward = seconds[m] + (seconds["Global1.2"] if shared else 0.)
        stats[m] = dict(frames=n, miou=miou.item(), accuracy=e.getacc().item(),
                        small_miou=cls[SMALL_CLASSES].mean().item(), loss=losses[m]/n,
                        class_iou=cls.tolist(), pred_by_gt=e.conf_matrix.tolist(),
                        forward_seconds=forward, seconds_per_frame=forward/n,
                        exclusive_forward_seconds=seconds[m], scoring_seconds=scoring[m],
                        peak_allocated_GiB=max(peaks[m], peaks[modes[0]] if shared else 0)/2**30,
                        peak_reserved_GiB=max(reserved[m], reserved[modes[0]] if shared else 0)/2**30)
    return dict(frames=n, frame_sha256=manifest.hexdigest(), wall_seconds=elapsed, modes=stats,
                observed=None if baseline else obs.result())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true", help="Use first two batches only")
    cli.add_argument("--dataset", default="SemanticKitti")
    args = cli.parse_args()
    folder = OUT / ("smoke" if args.smoke else "full")
    folder.mkdir(exist_ok=False, parents=True)
    logger.add(folder / "evaluation.log")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one CUDA GPU")
    arch, data, ref, weights, meta = source()
    t = Trainer(arch, data, args.dataset, str(folder), logger, evaluation_only=True)
    try:
        loader = t.parser.get_valid_set()
        if (len(loader.dataset) != 4071 or t.parser.valid_sequences != [8] or loader.batch_size != 2
                or loader.drop_last or not isinstance(loader.sampler, SequentialSampler)
                or loader.dataset.is_train or loader.dataset.copy_paste_prob
                or tuple(t.parser.get_xentropy_class_string(i) for i in range(20)) != CLASS_NAMES
                or [i for i, flag in data["learning_ignore"].items() if flag] != [0]):
            raise ValueError("Invalid validation dataset")
        t.model.load_state_dict(weights, strict=True)
        del weights
        t.model.eval().requires_grad_(False)
        assert not hasattr(t, "optimizer") and not hasattr(t, "scheduler")
        assert meta["state_sha256"] == digest(t.model.state_dict())
        meta.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    precision=torch.get_float32_matmul_precision(), amp=False,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                    cudnn_version=torch.backends.cudnn.version(), command=sys.argv)
        limit = 2 if args.smoke else None
        base = evaluate(t, True, limit)
        delta = {k: base["modes"][MODES[0]][k] - ref[k] for k in TOL}
        ok = all(abs(delta[k]) <= tol for k, tol in TOL.items())
        record = dict(meta=meta, reference=ref, baseline=base, delta=delta, tolerances=TOL,
                      gate=None if args.smoke else ok)
        save(folder/"baseline.json", record)
        if not args.smoke and not ok:
            raise RuntimeError(f"Global1.0 reproduction failed: {delta}")
        logger.info("Baseline {}: {}; proceeding to shared Stage1", "smoke" if args.smoke else "gate", delta)
        record["comparison"] = evaluate(t, False, limit)
        assert record["comparison"]["frame_sha256"] == base["frame_sha256"]
        record["after_state_sha256"] = digest(t.model.state_dict())
        assert record["after_state_sha256"] == meta["state_sha256"]
        save(folder/"results.json" if args.smoke else OUT/"results.json", record)
        logger.info("Finished {} with unchanged model hash", folder)
    finally:
        t.writer.close()


if __name__ == "__main__":
    main()
