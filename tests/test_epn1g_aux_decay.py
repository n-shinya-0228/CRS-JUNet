import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from train_pointnet_only_rawcp_paper3_9class_e1g import check_production_report, recipe, e1f
from trainer_C2_PNOnly_Paper9_E1g import Trainer, aux_weights


class AuxiliaryDecay(unittest.TestCase):
    def test_boundaries_and_interpolation(self):
        for epoch, second, fourth in ((0, .30, .15), (10, .30, .15), (15, .20, .10),
                                      (20, .10, .05), (25, 0., 0.), (99, 0., 0.)):
            with self.subTest(epoch=epoch):
                weights = aux_weights(epoch)
                self.assertAlmostEqual(weights["aux2"], second)
                self.assertAlmostEqual(weights["aux4"], fourth)
                self.assertEqual(weights["aux8"], .10)
        for e in range(11, 26):
            self.assertAlmostEqual(aux_weights(e-1)["aux2"] - aux_weights(e)["aux2"], .02)

    def test_recipe_matches_resolved_e1f_except_two_changes(self):
        arch, data = recipe()
        self.assertEqual(arch.pop("feature_regeneration"), "partial")
        self.assertEqual(arch.pop("training_feature_cache"), "e1g_deterministic_pnonly")
        self.assertEqual(arch.pop("auxiliary_loss")["linear_decay_heads"], ["aux2", "aux4"])
        self.assertEqual((arch, data), e1f.recipe())
        self.assertEqual(arch["train"]["batch_size"], 2)
        self.assertFalse(arch["train"]["early_stopping"]["enabled"])

    def test_fixed_weight_validation_after_and_during_decay(self):
        t = Trainer.__new__(Trainer)
        t.criterion_main = torch.nn.CrossEntropyLoss(ignore_index=0)
        t.lovasz = lambda prob, y: prob.mean()
        t.w_boundary, t.w_lovasz, t.w_paste = .20, .50, .0
        t.boundary_criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
        labels = torch.tensor([[[1, 2]], [[0, 1]]])
        outputs = {k: torch.randn(2, 3, 1, 2, generator=torch.Generator().manual_seed(i))
                   for i, k in enumerate(("logits", "aux2", "aux4", "aux8"))}
        outputs["boundary"] = torch.zeros(2, 1, 1, 2)
        boundary, mask = torch.ones_like(outputs["boundary"]), torch.ones_like(outputs["boundary"])
        fixed = None
        for epoch in (0, 10, 15, 20, 25, 99):
            weights = aux_weights(epoch)
            t.w_aux2, t.w_aux4, t.w_aux8 = weights.values()
            t.comparing_losses = True
            t.fixed_loss_total, t.fixed_loss_scans = torch.zeros((), dtype=torch.double), 0
            current = t._mix_losses(outputs, labels, boundary, mask)
            if fixed is None:
                fixed = current
            self.assertEqual(t.fixed_loss_scans, len(labels))
            self.assertAlmostEqual((t.fixed_loss_total / t.fixed_loss_scans).item(), fixed.item(), places=6)
            if epoch > 10:
                self.assertLess(current.item(), fixed.item())

    def test_gate_binds_exact_production_manifest_and_benchmark(self):
        cache = SimpleNamespace(key="spec", root=Path("/production/spec"))
        complete = dict(key=cache.key, scans=19130, manifest_sha256="entries")
        identity = dict(dataset="/raw", encoder_sha256="encoder", sources={"verify": "sha"})
        report = dict(passed=True, parity_passed=True, speed_passed=True, cache_scope="complete production",
                      identity=identity, cache_key=cache.key, complete=complete, manifest_sha256="entries",
                      cache_root=str(cache.root))
        check_production_report(report, cache, complete, identity)
        for key, value in (("cache_scope", "bounded diagnostic"), ("cache_root", "/sample/spec"),
                           ("speed_passed", False), ("parity_passed", False), ("complete", None),
                           ("manifest_sha256", "stale"), ("identity", dict(dataset="/other"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_production_report(dict(report, **{key: value}), cache, complete, identity)


if __name__ == "__main__":
    unittest.main()
