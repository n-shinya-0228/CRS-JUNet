import copy
import json
import unittest

import torch

import train_pointnet_only_rawcp_paper3_9class_e1f as run
from trainer_C2_PNOnly_Paper9_E1f import BoundedGradScaler, legacy_amp_upgrade


class AmpRecovery(unittest.TestCase):
    def test_scale_cap_keeps_finite_updates_and_normal_backoff(self):
        p = torch.nn.Parameter(torch.tensor(1.))
        opt = torch.optim.SGD([p],lr=.01)
        scaler = BoundedGradScaler("cpu",growth_interval=1)
        original = dict(scaler.state_dict(),scale=2.**121)
        scaler.load_state_dict(original)
        self.assertEqual(original["scale"],2.**121)
        self.assertEqual(scaler.get_scale(),65536.)
        def step(mult):
            opt.zero_grad()
            scaler.scale(p*mult).backward()
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
        step(1.)
        self.assertEqual(scaler.get_scale(),65536.)
        self.assertAlmostEqual(p.item(),.99)
        before = p.detach().clone()
        step(float("inf"))
        self.assertTrue(torch.equal(before,p))
        self.assertEqual(scaler.get_scale(),32768.)
        step(1.)
        self.assertEqual(scaler.get_scale(),65536.)
        with self.assertRaises(ValueError):
            scaler.load_state_dict(dict(original,scale=float("nan")))

    def test_migration_does_not_bypass_other_source_pins(self):
        old = json.loads((run.RUN/"metadata.json").read_text())["identity"]
        new = run.signature("SemanticKitti")
        self.assertTrue(legacy_amp_upgrade(old,new,21))
        self.assertFalse(legacy_amp_upgrade(old,new,20))
        unexpected = copy.deepcopy(new)
        unexpected["sources"]["lib/models/SJNet3_PointNet.py"] = "changed"
        self.assertFalse(legacy_amp_upgrade(old,unexpected,21))
