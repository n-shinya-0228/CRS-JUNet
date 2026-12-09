import contextlib
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import resume_pointnet_e1f_amp as runner


class RecoveryTests(unittest.TestCase):
    def exercise(self, scale, fault=None):
        t = runner.ResumeTrainer.__new__(runner.ResumeTrainer)
        t.device = torch.device("cpu")
        t.model = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.zeros_(t.model.weight)
        t.optimizer = torch.optim.SGD(t.model.parameters(), lr=.01)
        scaler = runner.DiagnosticScaler
        t.scaler = scaler("cpu", init_scale=scale)
        t.next_epoch = t.next_batch = 0
        t.cover = type("FixtureCoverage", (), {"total":{"pasted":{}}})()
        counter, values = Counter(), []

        def prepare(_trainer, _batch):
            counter["prepare"] += 1
            return torch.tensor([[40., 42.]])

        def update(trainer, batch):
            x = trainer.batch_input(batch)
            counter["forward"] += 1
            if fault:
                raise RuntimeError(fault)
            trainer.optimizer.zero_grad(set_to_none=True)
            x = x + torch.rand_like(x)
            loss = 1 + trainer.model(x).sum()
            values.append((x.clone(), loss.item()))
            trainer.scaler.scale(loss).backward()
            trainer.scaler.unscale_(trainer.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 5.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite segmentation gradients")
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
            counter["step_then_tally"] += 1
            return loss.item(), None, None, {"gradient_norm":norm.item()}

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(runner, "DiagnosticScaler", side_effect=lambda _:scaler("cpu")))
            stack.enter_context(patch.object(torch.cuda, "get_rng_state", return_value=None))
            stack.enter_context(patch.object(torch.cuda, "set_rng_state"))
            stack.enter_context(patch.object(runner.Trainer, "batch_input", prepare))
            stack.enter_context(patch.object(runner.Trainer, "update", update))
            path = Path(tmp)/"events.jsonl"
            t.arm(path)
            if fault:
                with self.assertRaisesRegex(RuntimeError, fault):
                    t.update([{"epoch":0, "scan_id":"fixture"}])
            else:
                t.update([{"epoch":0, "scan_id":"fixture"}])
            records = [json.loads(line) for line in path.read_text().splitlines()]
        return t, counter, values, records

    def test_overflow_replays_one_batch_one_optimizer_step(self):
        t, c, v, events = self.exercise(2.**124)
        self.assertEqual(c, {"prepare":1, "forward":2, "step_then_tally":1})
        torch.testing.assert_close(v[0][0], v[1][0], rtol=0, atol=0)
        self.assertEqual(v[0][1], v[1][1])
        self.assertTrue(events[1]["nonfinite_before_clip"])
        self.assertEqual(events[2]["event"], "same_batch_recovered")
        self.assertEqual(t.scaler.state_dict()["scale"], 65536.)
        self.assertTrue(t.model.weight.isfinite().all())

    def test_normal_step_keeps_original_growth_policy(self):
        t, c, _, events = self.exercise(65536.)
        self.assertEqual(c, {"prepare":1, "forward":1, "step_then_tally":1})
        self.assertEqual(t.scaler.state_dict()["growth_interval"], 2000)
        self.assertEqual([e["event"] for e in events], ["restore","update_ok"])

    def test_nonfinite_forward_loss_is_not_retried(self):
        _, c, _, _ = self.exercise(2.**124, "Nonfinite training loss")
        self.assertEqual(c, {"prepare":1, "forward":1})


if __name__ == "__main__":
    unittest.main()
