"""Small E-PN.1i checks beyond the existing CPU and GPU preflight."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import islice
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_pointnet_only_rawcp_paper3_9class_e1i as run
from trainer_C2_PNOnly_Paper9_E1i import ComparisonPaused, Trainer
from trainer_C2_PointNetOnly import EarlyStopping, build_scheduler
from lib.utils.raw_point_copy_paste_e1e import CLASSES


def comparison_boundary(arch, data):
    history = run.read(run.BASE / "training_history.json")
    with tempfile.TemporaryDirectory(dir=run.PRE) as temp:
        trainer = Trainer.__new__(Trainer)
        trainer.ARCH, trainer.DATA = arch, data
        trainer.root, trainer.context_mask = Path(temp), "c2"
        trainer.identity = {"boundary_test": True}
        trainer.model = torch.nn.Linear(2, 1)
        trainer.ema_model = torch.nn.Linear(2, 1)
        trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=.002, weight_decay=.01)
        trainer.scheduler = build_scheduler(trainer.optimizer, arch["train"])
        trainer.scaler = torch.amp.GradScaler("cpu")
        trainer.early_stopping = EarlyStopping(**arch["train"]["early_stopping"])
        trainer.writer = Mock()
        trainer.groups = {c: [{"donor_id": "fixture"}] for c in CLASSES}
        trainer.total_selected = {c: Counter(fixture=4) for c in CLASSES}
        trainer.total_success = {c: Counter(fixture=3) for c in CLASSES}
        trainer.cumulative = {c: {"fixture"} for c in CLASSES}
        trainer.history = history[:20]
        trainer.best = {}
        trainer.tic = time.perf_counter()
        for epoch, row in enumerate(history[:21]):
            trainer.epoch_lr = trainer.optimizer.param_groups[0]["lr"]
            assert trainer.epoch_lr == row["lr"]
            trainer.optimizer.zero_grad()
            trainer.scaler.scale(trainer.model(torch.ones(1, 2)).square().sum()).backward()
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
            trainer.scheduler.step()
            trainer.early_stopping.update(row["valid"]["miou"], epoch)
        assert all(int(state["step"]) == 21 for state in trainer.optimizer.state.values())
        for name, metric in (("best_val", "miou"), ("best_small", "small_miou"), ("best_cp9", "cp9_miou")):
            best = max(history[:20], key=lambda row: row["valid"][metric])
            trainer.best[name] = dict(metric=metric, epoch=best["epoch"], score=best["valid"][metric])
        # Older best files stand in for the already published earlier epochs.
        for name in trainer.best:
            (trainer.root / (name + ".path")).touch()
        row = history[20]
        trainer.train_metrics, trainer.last_metrics = row["train"], row["valid"]
        trainer.raw_stats, trainer.cover = row["cp"], row["coverage"]
        trainer.best_val_epoch = max(history[:21], key=lambda row: row["valid"]["miou"])["epoch"]
        with patch("trainer_C2_PNOnly_Paper9_E1i.rng_state", return_value={}), \
             patch("trainer_C2_PNOnly_Paper9_E1i.restore_rng") as restore, \
             patch("report_pnonly_e1f.coverage_plot"):
            try:
                trainer._save_checkpoint(20, .1, history[trainer.best_val_epoch]["valid"]["miou"])
            except ComparisonPaused:
                assert run.read(trainer.root / "status.json") == dict(
                    status="comparison_paused", epoch=20, completed_epochs=21, next_epoch=21)
            else:
                raise AssertionError("Epoch 20 comparison did not pause")
            expected = deepcopy(run.g.resume_signature(trainer))
            stopping = trainer.early_stopping.state_dict()
            assert (trainer.root / "comparison_21.json").is_file()
            with torch.no_grad():
                for parameter in (*trainer.model.parameters(), *trainer.ema_model.parameters()):
                    parameter.zero_()
            trainer.optimizer.state.clear()
            trainer.scheduler.last_epoch = 0
            trainer.scaler.load_state_dict(torch.amp.GradScaler("cpu", init_scale=16).state_dict())
            trainer.best.clear()
            trainer.cumulative.clear()
            trainer.total_selected.clear()
            trainer.total_success.clear()
            trainer.early_stopping.bad_epochs = 999
            trainer.resume_latest()
            restore.assert_called_once_with({})
            assert trainer.start_epoch == 21
            actual = run.g.resume_signature(trainer)
            assert actual == expected, [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
            assert trainer.early_stopping.state_dict() == stopping
            assert all(donors == {"fixture"} for donors in trainer.cumulative.values())
            assert trainer.optimizer.param_groups[0]["lr"] == history[21]["lr"]
        run.jsonfile(run.PRE / "comparison_stop_test.json", dict(
            passed=True, prior_boundary_test=str(run.PRE / "cpu_test.json"), epoch=20,
            next_epoch=21, lr_0_to_20_matches=True, lr_epoch21=history[21]["lr"],
            max_epochs=arch["train"]["max_epochs"], cosine_epochs=arch["train"]["cos_epochs"],
            optimizer_ema_scaler_scheduler_best_early_stopping_coverage_restored=True))


@torch.no_grad()
def deletion_case(trainer, scan):
    from lib.utils.pnonly_rawcp import encoder_precision

    original = trainer.raw[int(scan.split("/")[1])]
    assert original["scan_id"] == scan
    with encoder_precision():
        cells, inverse, valid = run.old.grid(original["points"], trainer.device)
    rows = np.flatnonzero(valid)
    counts = np.bincount(inverse)
    single = int(np.flatnonzero(counts == 1)[0])
    multiple = int(np.flatnonzero(counts > 1)[0])
    deleted = [int(rows[inverse == single][0]), int(rows[inverse == multiple][0])]
    keep = np.ones(len(original["points"]), dtype=bool)
    keep[deleted] = False
    edited = dict(original, points=original["points"][keep], packed=original["packed"][keep])
    base = trainer.cache.load(scan, original["points"], original["packed"])
    mapping = trainer.DATA["learning_map"]
    full = run.old.regenerate(edited, trainer.encoder, mapping)
    partial, stats = run.h.regenerate_cached(edited, trainer.encoder, mapping, base)
    diffs = {key: run.h.compare_tensors(a, b) for key, a, b in zip(
        ("pointnet16", "mask", "labels", "height", "paste"), full, partial)}
    assert all(v["different_values"] == 0 for v in diffs.values()), diffs
    assert (stats["changed_cells"], stats["recomputed_cells"], stats["full_fallbacks"]) == (2, 1, 0), stats
    assert not full[1].flatten()[int(cells[single])]
    assert full[1].flatten()[int(cells[multiple])]
    parity = run.h.model_parity(trainer, full, partial, False)
    assert parity["passed"], parity
    return dict(kind="deletion_empty_and_occupied", scan=scan, deleted_rows=deleted,
                diffs=diffs, stats=stats, fp32=parity)


def explicit_gpu_cases(arch, data):
    signature, cache = run.h.check_inputs("SemanticKitti", False)
    directory = run.PRE / f"explicit_cases_{time.time_ns()}"
    directory.mkdir()
    trainer = run.make(directory, arch, data, "SemanticKitti", signature, cache)
    try:
        # Replace only this test object's CP config and preserve the formal config object.
        trainer.cp = dict(trainer.cp, probability=1.)
        trainer.ema_model.eval()
        cases = run.h.regression(trainer)
        cases.append(deletion_case(trainer, cases[0]["scan"]))
        assert arch["raw_copy_paste"]["probability"] == .25
        trainer.cp = arch["raw_copy_paste"]
        trainer.checking = True
        trainer.current_epoch = 55
        weights = run.h.aux_weights(55)
        trainer.w_aux2, trainer.w_aux4, trainer.w_aux8 = (weights[k] for k in ("aux2", "aux4", "aux8"))
        trainer.validate(islice(trainer.parser.validloader, 1), trainer.model,
                         run.old.iouEval(20, trainer.device, [0]), trainer.parser.get_xentropy_class_string)
        validation = trainer.last_metrics
        assert validation["loss_fixed_aux"] > validation["loss"]
        run.jsonfile(directory / "explicit_cases.json", dict(
            passed=True, forced_probability=1., formal_probability=.25,
            regression=cases, aux_decay_validation=validation))
        print(directory)
    finally:
        trainer.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    arch, data = run.recipe()
    if args.gpu:
        explicit_gpu_cases(arch, data)
    else:
        comparison_boundary(arch, data)
