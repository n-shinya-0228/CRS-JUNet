"""CPU regression checks against the unmodified reference experiment."""

import ast
import copy
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml

from lib.dataset.SemanticKitti_PointNet import SemanticKitti as ReferenceDataset
from lib.dataset.SemanticKitti_PointNetOnly import SemanticKitti
from lib.dataset.Parser_PointNetOnly import Parser, bev_collate_fn


ROOT = Path(__file__).resolve().parents[1]


class PointNetOnlyDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.h, self.w = 8, 16
        seq = Path(self.tmp.name) / "sequences/00"
        self.polar_path = seq / "polar_512_prlb/000000.pt"
        self.cache_path = seq / "pointnet_16ch/000000.pt"
        self.polar_path.parent.mkdir(parents=True)
        self.cache_path.parent.mkdir(parents=True)
        ids = torch.tensor([0, 5, 12, 32, 80, 126])
        mask = torch.zeros(1, self.h * self.w)
        mask[:, ids] = 1
        labels = torch.zeros(self.h * self.w, dtype=torch.long)
        labels[ids] = torch.arange(1, 7)
        self.polar = dict(
            proj_tensor=torch.arange(7 * self.h * self.w).float().reshape(7, self.h, self.w) / 30 - 3,
            mask_t=mask.reshape(1, self.h, self.w),
            labels_t=labels.reshape(self.h, self.w),
        )
        self.cache = dict(
            cell_ids=ids, features=torch.arange(96).reshape(6, 16).half(),
            feature_dim=16, H=self.h, W=self.w, max_radius=51.2,
        )
        self.save(self.polar_path, self.polar)
        self.save(self.cache_path, self.cache)
        self.sensor = dict(img_prop=dict(height=self.h, width=self.w))
        self.data_cfg = dict(
            labels={i: str(i) for i in range(20)}, color_map={i: [i, i, i] for i in range(20)},
            learning_map={i: i for i in range(20)}, learning_map_inv={i: i for i in range(20)},
            split=dict(train=[0], valid=[0], test=[0]),
        )
        self.kwargs = dict(root=self.tmp.name, sequences=[0], sensor=self.sensor,
                           **{key: self.data_cfg[key] for key in
                              ("labels", "color_map", "learning_map", "learning_map_inv")})

    @staticmethod
    def save(path, value):
        with gzip.open(path, "wb") as stream:
            torch.save(value, stream)

    def test_dense_features_interface_and_collate(self):
        sample = SemanticKitti(**self.kwargs)[0]
        self.assertEqual(len(sample), 16)
        expected = torch.zeros(16, self.h * self.w)
        expected[:, self.cache["cell_ids"]] = self.cache["features"].float().T
        torch.testing.assert_close(sample[0], expected.reshape(16, self.h, self.w), rtol=0, atol=0)
        self.assertEqual(sample[14].sum().item(), 0.0)
        batch = bev_collate_fn([sample, sample, sample])
        self.assertEqual(batch[0].shape, (3, 16, self.h, self.w))
        self.assertEqual(batch[8].shape, batch[2].shape)
        self.assertEqual(torch.cat(batch[:2], dim=1).shape, (3, 17, self.h, self.w))

    def test_augmentations_match_reference_for_same_seeds(self):
        reference = ReferenceDataset(**self.kwargs, is_train=True, copy_paste_prob=0.0)
        dataset = SemanticKitti(**self.kwargs, is_train=True)
        for seed in range(20):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                old = reference[0]
                torch.manual_seed(seed)
                new = dataset[0]
                torch.testing.assert_close(new[0], old[0][7:], rtol=0, atol=0)
                for slot in (1, 2, 14):
                    torch.testing.assert_close(new[slot], old[slot], rtol=0, atol=0)
                torch.testing.assert_close(new[8], old[0][0], rtol=0, atol=0)
                self.assertEqual(new[14].sum().item(), 0.0)

    def test_handcrafted_values_cannot_enter_features(self):
        dataset = SemanticKitti(**self.kwargs)
        before = dataset[0]
        self.polar["proj_tensor"].fill_(123.0)
        self.save(self.polar_path, self.polar)
        after = dataset[0]
        torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[8], after[8]))

    def test_copy_paste_is_rejected_and_disabled_for_all_splits(self):
        with self.assertRaisesRegex(ValueError, "copy_paste_prob"):
            SemanticKitti(**self.kwargs, copy_paste_prob=0.75)
        cfg = dict(train=dict(batch_size=3, workers=0, copy_paste_prob=0.0),
                   dataset=dict(sensor=self.sensor))
        parser = Parser(self.tmp.name, self.data_cfg, cfg)
        for ds in (parser.train_dataset, parser.valid_dataset, parser.test_dataset):
            self.assertEqual(ds.copy_paste_prob, 0.0)
            self.assertEqual(ds[0][14].sum().item(), 0.0)
        cfg["train"]["copy_paste_prob"] = 0.75
        with self.assertRaisesRegex(ValueError, "copy_paste_prob"):
            Parser(self.tmp.name, self.data_cfg, cfg)

    def test_missing_cache_fails_early(self):
        self.cache_path.unlink()
        with self.assertRaises(FileNotFoundError):
            SemanticKitti(**self.kwargs)

    def test_invalid_cache_is_rejected(self):
        changes = [dict(feature_dim=7), dict(H=9), dict(max_radius=60.0),
                   dict(features=torch.zeros(6, 15)),
                   dict(features=torch.full((6, 16), float("nan"))),
                   dict(features=torch.full((6, 16), float("inf"))),
                   dict(cell_ids=torch.tensor([-1, 5, 12, 32, 80, 126]))]
        for change in changes:
            with self.subTest(change=list(change)):
                self.save(self.cache_path, {**self.cache, **change})
                with self.assertRaises(ValueError):
                    SemanticKitti(**self.kwargs)[0]

    def test_occupancy_mismatch_is_rejected(self):
        self.polar["mask_t"].zero_()
        self.save(self.polar_path, self.polar)
        with self.assertRaisesRegex(ValueError, "occupancy mismatch"):
            SemanticKitti(**self.kwargs)[0]


class ReferenceParityTests(unittest.TestCase):
    def test_model_only_changes_input_and_name(self):
        reference = (ROOT / "lib/models/SJNet3_PointNet.py").read_text()
        expected = reference.replace("SJNet3_PointNet", "SJNet3_PointNetOnly")
        expected = expected.replace("in_channels: int = 24", "in_channels: int = 17")
        expected = expected.replace("self.in_channels != 24", "self.in_channels != 17")
        expected = expected.replace("expects 24 channels", "expects 17 channels")
        expected = expected.replace("(7 handcrafted + 16 PointNet + 1 mask)", "(16 PointNet + 1 mask)")
        actual = (ROOT / "lib/models/SJNet3_PointNetOnly.py").read_text()
        self.assertEqual(ast.dump(ast.parse(expected)), ast.dump(ast.parse(actual)))

    def test_loss_ema_scheduler_and_training_loop_unchanged(self):
        source = (ROOT / "lib/trainer/trainer_PointNet.py").read_text()
        for name in ("SemanticKitti_PointNet", "Parser_PointNet", "SJNet3_PointNet", "trainer_PointNet"):
            source = source.replace(name, name + "Only")
        source = source.replace('"in_channels", 24', '"in_channels", 17')
        old = ast.parse(source)
        new = ast.parse((ROOT / "lib/trainer/trainer_PointNetOnly.py").read_text())
        old_trainer = next(node for node in old.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
        new_trainer = next(node for node in new.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
        old_methods = {node.name: node for node in old_trainer.body if isinstance(node, ast.FunctionDef)}
        new_methods = {node.name: node for node in new_trainer.body if isinstance(node, ast.FunctionDef)}
        for name in old_methods.keys() - {"train_epoch", "validate"}:
            with self.subTest(method=name):
                self.assertEqual(ast.dump(old_methods[name]), ast.dump(new_methods[name]))
        for name in ("FocalLoss", "SobelFilter"):
            lhs = next(node for node in old.body if isinstance(node, ast.ClassDef) and node.name == name)
            rhs = next(node for node in new.body if isinstance(node, ast.ClassDef) and node.name == name)
            self.assertEqual(ast.dump(lhs), ast.dump(rhs))

    def test_config_only_changes_experiment_fields(self):
        old = yaml.safe_load((ROOT / "config/arch/sjnet_pointnet24.yaml").read_text())
        new = yaml.safe_load((ROOT / "config/arch/sjnet_pointnet17.yaml").read_text())
        expected = copy.deepcopy(old)
        expected["model"].update(name="SJNet3_PointNetOnly", in_channels=17)
        expected["train"]["copy_paste_prob"] = 0.0
        self.assertIn(new["train"]["batch_size"], (2, 3))
        expected["train"]["batch_size"] = new["train"]["batch_size"]
        self.assertEqual(expected, new)


class EntryPointTests(unittest.TestCase):
    def run_entry(self, log_path, extra):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "train_pointnet_only.py"),
             "--dataset", "unused", "--arch_cfg", "unused.yaml",
             "--log", str(log_path), *extra],
            cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, timeout=30,
        )

    def test_existing_log_is_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "existing-checkpoint"
            sentinel.write_bytes(b"do not overwrite")
            result = self.run_entry(tmp, ["--smoke_batches", "3"])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("Log path already exists", result.stderr)
            self.assertEqual(sentinel.read_bytes(), b"do not overwrite")
            self.assertEqual(list(Path(tmp).iterdir()), [sentinel])

    def test_train_only_mode_cannot_start_full_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "not-created"
            result = self.run_entry(log, ["--smoke_train_only"])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("requires --smoke_batches", result.stderr)
            self.assertFalse(log.exists())

    def test_typo_cannot_silently_start_full_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "not-created"
            result = self.run_entry(log, ["--smoke_batch", "3"])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("Unrecognized arguments", result.stderr)
            self.assertFalse(log.exists())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
