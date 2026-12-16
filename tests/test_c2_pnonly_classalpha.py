from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

import evaluate_c2_pnonly_classalpha as ev
from eval_c2_pointnetonly_soft import build_alpha_maps
from lib.models.SJNet3_C2_PointNetOnly import SJNet3_C2_PointNetOnly


class FixedAlpha(unittest.TestCase):
    def test_native_best(self):
        arch, _, ref, weights, meta = ev.source()
        self.assertTrue(arch["train"].get("use_ema", True))
        self.assertEqual(meta["epoch"], 16)
        self.assertEqual(meta["best_val_iou"], ref["miou"])
        self.assertEqual(meta["selected"], "model_ema")
        model = SJNet3_C2_PointNetOnly()
        model.load_state_dict(weights, strict=True)
        self.assertEqual(ev.digest(model.state_dict()), meta["state_sha256"])

    def test_maps(self):
        table = torch.tensor(ev.ALPHA_TABLE)
        logits = (torch.eye(20) * 2).T.reshape(1, 20, 1, 20)
        mask = torch.ones(1, 1, 1, 20)
        for hard, expected in ((True, table), (False, (table * (np.exp(2)-1) + table.sum()) /
                                                (np.exp(2) + 19))):
            got = ev.alpha_map(logits, mask, hard)
            self.assertEqual(got.shape, mask.shape)
            torch.testing.assert_close(got.flatten(), expected)
        mask[..., ::2] = 0
        for hard, lab in zip((True, False), build_alpha_maps(logits, mask)):
            a = ev.alpha_map(logits, mask, hard)
            torch.testing.assert_close(a, lab)
            self.assertTrue((a[..., ::2] == 1.2).all())

    @torch.inference_mode()
    def test_shared_forward_and_gt_independence(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        m = SJNet3_C2_PointNetOnly().eval().requires_grad_(False)
        sha = ev.digest(m.state_dict())
        x = torch.randn(1, 17, 32, 320)
        x[:, 16:] = (x[:, 16:] > 0).float()
        x[:, :16] *= x[:, 16:]
        a = ev.alpha_map(m(x)["logits"], x[:, 16:], True)
        stem = m.point_stem(x[:, :16])
        torch.testing.assert_close(m.point_context(stem, a), stem + a * m.point_context.local(stem))
        with self.assertRaises(ValueError):
            m(x[:, :16])
        fixed = list(ev.predictions(m, x, True, lambda _: nullcontext()))[0][1]
        for k, v in m.inference_alpha(x, 1.).items():
            torch.testing.assert_close(fixed[k], v, rtol=0, atol=0)
        stage = m.inference_alpha(x, 1.2)["logits"]
        calls = []
        hook = m.point_context.register_forward_pre_hook(lambda _, args: calls.append(id(m)))
        def run(gt):
            output = {}
            for mode, out, scale in ev.predictions(m, x, False, lambda _: nullcontext()):
                logits = out["logits"]
                self.assertEqual(logits.shape, (1, 20, 32, 320))
                self.assertTrue(all(v.isfinite().all() and not v.requires_grad for v in out.values()))
                if scale is not None:
                    self.assertTrue(scale.isfinite().all())
                output[mode] = (logits, scale)
                self.assertEqual(gt.shape, logits[:, 0].shape)
            return output
        ref = run(torch.zeros_like(x[:, 0]))
        again = run(torch.ones_like(x[:, 0]))
        hook.remove()
        self.assertEqual(calls, [id(m)] * 6)
        torch.testing.assert_close(ref["Global1.2"][0], stage, atol=0, rtol=0)
        for key in ref:
            torch.testing.assert_close(ref[key], again[key], atol=0, rtol=0)
        self.assertEqual(ev.digest(m.state_dict()), sha)

    def test_correction_metrics_and_ema_vs_validator(self):
        logits = torch.zeros(1, 20, 1, 5)
        ids = torch.tensor([7, 8, 7, 8, 1]).view(1, 1, 1, 5)
        logits.scatter_(1, ids, 2.)
        labels = torch.tensor([[[2, 8, 7, 3, 0]]])
        height = torch.tensor([[[-1., 0., 0., -1., 0.]]])
        pred = ev.final_pred(logits, height)
        self.assertEqual(pred.flatten().tolist(), [2, 8, 7, 3, 1])
        e = ev.iouEval(20, "cpu", [0])
        native = ev.iouEval(20, "cpu", [0])
        e.addBatch(pred, labels)
        with tempfile.TemporaryDirectory() as log:
            t = ev.Trainer.__new__(ev.Trainer)
            t.use_ema, t.ema_model = True, Mock(return_value={"logits": logits})
            t.multi_gpu, t.gpu, t.w_boundary = False, False, 0
            t.expected_in_channels, t.current_epoch = 17, 16
            t.logger, t.writer, t.log = Mock(), Mock(), log
            t._mix_losses = Mock(return_value=torch.tensor(0.5))
            data = [None] * 16
            data[0], data[1], data[2], data[8] = torch.zeros(1,16,1,5), torch.ones(1,1,1,5), labels, height
            raw_model = Mock(side_effect=AssertionError("validator unexpectedly used raw training weights"))
            ev.Trainer.validate(t, [data], raw_model, native, ev.CLASS_NAMES.__getitem__)
            self.assertEqual(t.ema_model.call_count, 1)
            torch.testing.assert_close(native.conf_matrix, e.conf_matrix)
            metrics = json.loads((Path(log)/"validation_metrics.jsonl").read_text())
            self.assertEqual(metrics["miou"], e.getIoU()[0].item())
            self.assertEqual(metrics["accuracy"], e.getacc().item())

    def test_observed_stats(self):
        s = ev.Observed()
        gt, pred = np.array([6, 6, 1]), np.array([6, 1, 1])
        s.add_stage1(gt, pred)
        for m in ev.MODES[2:]:
            s.add_map(m, gt, pred, np.array([.6, 1., 1.]))
        out = s.result()
        row = out["gt_classes"][6]
        self.assertEqual(row["stage1_recall"], .5)
        self.assertEqual(row["Hard_mean"], .8)
        self.assertEqual(row["Hard_wrong_mean"], 1.)
        self.assertIsNone(out["gt_classes"][8]["stage1_recall"])


if __name__ == "__main__":
    unittest.main()
