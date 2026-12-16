"""Strict H2 ablation, fixed-buffer semantics, recipe parity, and bounded CLI tests."""

import ast
import copy
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

import torch
from torch import nn
import yaml

from lib.models.SJNet3_PointNetOnly_Local3x3 import (
    PointNetLocalContext as H2Context, SJNet3_PointNetOnly_Local3x3 as H2,
)
from lib.models.SJNet3_PointNetOnly_FixedAlpha12 import (
    FixedAlphaPointNetLocalContext as Context, SJNet3_PointNetOnly_FixedAlpha12 as H5,
)
from verify_h5_training_recipe import optimizer_scheduler_source, verify_recipe


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib/trainer'))
Trainer = importlib.import_module('trainer_PointNetOnly_FixedAlpha12').Trainer


def setUpModule():
    torch.set_num_threads(2)


class FixedAlphaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.context = Context()
        self.x = torch.randn(2, 16, 8, 32)
        self.mask = (torch.rand(2, 1, 8, 32) > 0.4).float()

    def test_buffer_not_parameter_and_state_dict_roundtrip(self):
        alpha = self.context.fixed_alpha
        self.assertEqual(alpha.shape, torch.Size([]))
        self.assertEqual(alpha.dtype, torch.float32)
        self.assertEqual(alpha.item(), torch.tensor(1.2).item())
        self.assertFalse(alpha.requires_grad)
        self.assertIsNone(alpha.grad)
        self.assertIn('fixed_alpha', dict(self.context.named_buffers()))
        self.assertNotIn('fixed_alpha', dict(self.context.named_parameters()))
        stream = io.BytesIO()
        torch.save(self.context.state_dict(), stream)
        stream.seek(0)
        restored = Context().to('cpu')
        restored.load_state_dict(torch.load(stream, weights_only=True))
        self.assertTrue(torch.equal(restored.fixed_alpha, alpha))
        self.assertEqual(restored.fixed_alpha.device.type, 'cpu')

    def test_exact_formula_alpha12_and_difference_from_alpha1(self):
        masked = self.x * self.mask
        context = self.context.act(self.context.norm(self.context.conv(masked)))
        expected = (masked + self.context.fixed_alpha * context) * self.mask
        actual = self.context(self.x, self.mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        reference = (masked + context) * self.mask
        self.assertGreater((actual - reference).abs().max().item(), 0.0)
        print(f'Local alpha=1.2 formula max error: {(actual - expected).abs().max().item()}; '
              f'alpha=1.0 difference max: {(actual - reference).abs().max().item()}', flush=True)

    def test_masks_both_before_and_after_context(self):
        actual = self.context(self.x, self.mask)
        self.assertEqual((actual * (1 - self.mask)).abs().max().item(), 0.0)
        changed = self.x + 1000 * (1 - self.mask)
        torch.testing.assert_close(actual, self.context(changed, self.mask), rtol=0, atol=0)
        zeros = self.context(self.x, torch.zeros_like(self.mask))
        self.assertTrue(torch.isfinite(zeros).all())
        self.assertEqual(zeros.abs().max().item(), 0.0)

    def test_ringconv_norm_and_padding_identical_to_h2(self):
        old = H2Context()
        self.assertIs(type(old.conv), type(self.context.conv))
        for name in ('pad_h', 'pad_w'):
            self.assertEqual(getattr(old.conv, name), getattr(self.context.conv, name))
        self.assertEqual(repr(old.norm), repr(self.context.norm))
        self.assertEqual(repr(old.act), repr(self.context.act))
        self.assertEqual(sum(p.numel() for p in self.context.parameters()), 2336)
        self.assertEqual(len([m for m in self.context.modules() if isinstance(m, nn.Conv2d)]), 1)
        with torch.no_grad():
            self.context.conv.conv.weight.zero_()
            self.context.conv.conv.weight[0, 0].fill_(1)
        x = torch.zeros_like(self.x)
        x[0, 0, 0, -1] = 1
        out = self.context.conv(x)
        self.assertEqual(out[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(out[0, 0, -1, 0].item(), 0.0)

    def test_optimizer_updates_ringconv_not_alpha(self):
        optimizer = torch.optim.AdamW(self.context.parameters(), lr=0.003, weight_decay=0.005)
        alpha = self.context.fixed_alpha.detach().clone()
        weight = self.context.conv.conv.weight.detach().clone()
        self.context(self.x, self.mask).square().mean().backward()
        grad = self.context.conv.conv.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(weight, self.context.conv.conv.weight))
        self.assertTrue(torch.equal(alpha, self.context.fixed_alpha))
        self.assertIsNone(self.context.fixed_alpha.grad)
        self.assertNotIn(id(self.context.fixed_alpha), {id(p) for g in optimizer.param_groups for p in g['params']})


class H2ModelParityTests(unittest.TestCase):
    def test_model_source_only_adds_fixed_scalar_multiplication(self):
        old = (ROOT / 'lib/models/SJNet3_PointNetOnly_Local3x3.py').read_text()
        expected = old.replace('SJNet3_PointNetOnly_Local3x3', 'SJNet3_PointNetOnly_FixedAlpha12')
        expected = expected.replace('PointNetLocalContext', 'FixedAlphaPointNetLocalContext')
        expected = expected.replace('        self.act = nn.ReLU(inplace=True)',
                                    '        self.act = nn.ReLU(inplace=True)\n'
                                    "        self.register_buffer('fixed_alpha', torch.tensor(1.2, dtype=torch.float32))")
        expected = expected.replace('return (x + context) * mask', 'return (x + self.fixed_alpha * context) * mask')
        actual = (ROOT / 'lib/models/SJNet3_PointNetOnly_FixedAlpha12.py').read_text()
        old_tree, new_tree = ast.parse(expected), ast.parse(actual)
        # The module description is the only non-structural source difference.
        old_tree.body.pop(0)
        new_tree.body.pop(0)
        self.assertEqual(ast.dump(old_tree), ast.dump(new_tree))

    def test_parameter_count_seeded_initialization_and_all_head_equivalence(self):
        torch.manual_seed(0)
        old = H2(drop=0.3).eval()
        torch.manual_seed(0)
        new = H5(drop=0.3).eval()
        counts = tuple(sum(p.numel() for p in model.parameters()) for model in (old, new))
        self.assertEqual(counts, (28873322, 28873322))
        for name, tensor in old.state_dict().items():
            self.assertTrue(torch.equal(tensor, new.state_dict()[name]), name)
        self.assertEqual(new.state_dict().keys() - old.state_dict().keys(), {'local_context.fixed_alpha'})
        result = new.load_state_dict(old.state_dict(), strict=False)
        self.assertEqual(result.missing_keys, ['local_context.fixed_alpha'])
        self.assertEqual(result.unexpected_keys, [])
        x = torch.randn(2, 17, 32, 320)
        x[:, 16:17] = (torch.rand(2, 1, 32, 320) > 0.4).float()
        calls = dict(context=0, stem=0, head=0)

        def counter(name):
            def hook(module, args, out):
                calls[name] += 1
            return hook

        handles = [module.register_forward_hook(counter(name)) for name, module in (
            ('context', new.local_context), ('stem', new.stem_feat), ('head', new.final_logits))]
        try:
            with torch.no_grad():
                # Unit-test-only override. No learned checkpoint is loaded.
                new.local_context.fixed_alpha.fill_(1.0)
                expected, actual = old(x), new(x)
            self.assertEqual(calls, dict(context=1, stem=1, head=1))
            self.assertEqual(set(actual), {'logits', 'aux2', 'aux4', 'aux8', 'boundary'})
            errors = {}
            for name in actual:
                channels = 1 if name == 'boundary' else 20
                self.assertEqual(actual[name].shape, (2, channels, 32, 320))
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
                errors[name] = (actual[name] - expected[name]).abs().max().item()
            print(f'H2/H5 parameter counts: {counts}; alpha=1 all-head max errors: {errors}', flush=True)
        finally:
            with torch.no_grad():
                new.local_context.fixed_alpha.fill_(1.2)
            for handle in handles:
                handle.remove()


class RecipeTests(unittest.TestCase):
    def test_config_matches_h2_and_saved_actual_h2_training_config(self):
        old = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_local3x3.yaml').read_text())
        saved = yaml.safe_load((ROOT / 'logs/SJNet3_PointNetOnly_Local3x3_17ch/arch_cfg.yaml').read_text())
        new = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_fixedalpha12.yaml').read_text())
        self.assertEqual(old, saved)
        new['model']['name'] = old['model']['name']
        self.assertEqual(new, old)
        self.assertEqual((new['train']['batch_size'], new['train']['max_epochs'], new['train']['copy_paste_prob']), (2, 100, 0.0))
        self.assertEqual((ROOT / 'config/labels/semantic-kitti.yaml').read_bytes(),
                         (ROOT / 'logs/SJNet3_PointNetOnly_Local3x3_17ch/data_cfg.yaml').read_bytes())

    def test_full_trainer_unchanged_except_names_safety_buffer_and_metric_recording(self):
        old = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        new = (ROOT / 'lib/trainer/trainer_PointNetOnly_FixedAlpha12.py').read_text()
        new = new.replace('SJNet3_PointNetOnly_FixedAlpha12', 'SJNet3_PointNetOnly_Local3x3')
        new = new.replace('trainer_PointNetOnly_FixedAlpha12', 'trainer_PointNetOnly_Local3x3')

        class StripH5Observations(ast.NodeTransformer):
            def visit_Import(self, node):
                return None if any(alias.name == 'json' for alias in node.names) else node

            def visit_FunctionDef(self, node):
                return None if node.name == '_record_validation_metrics' else self.generic_visit(node)

            def visit_Assign(self, node):
                targets = [ast.unparse(target) for target in node.targets]
                return None if 'self._metric_epoch' in targets or targets == ['alpha'] else self.generic_visit(node)

            def visit_If(self, node):
                text = ast.unparse(node)
                if ('H5 must start from scratch' in text or 'H5 requires a fixed scalar' in text
                        or 'fixed_alpha' in ast.unparse(node.test)):
                    return None
                return self.generic_visit(node)

            def visit_Expr(self, node):
                text = ast.unparse(node)
                if 'H5 fixed Local Context alpha' in text or 'self._record_validation_metrics(' in text:
                    return None
                return self.generic_visit(node)

        normalized = StripH5Observations().visit(ast.parse(new))
        self.assertEqual(ast.dump(ast.parse(old)), ast.dump(normalized))

    def test_actual_scheduler_source_and_all_100_used_lrs_match(self):
        self.assertEqual(
            ast.dump(optimizer_scheduler_source(ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py')),
            ast.dump(optimizer_scheduler_source(ROOT / 'lib/trainer/trainer_PointNetOnly_FixedAlpha12.py')),
        )
        report = verify_recipe()
        self.assertTrue(report['all_100_epoch_lrs_identical'])
        trace = report['traces']['H5']
        torch.testing.assert_close(torch.tensor(trace['used_lrs'][:4]),
                                   torch.tensor([0.0003, 0.0012, 0.0021, 0.003]), rtol=0, atol=0)
        self.assertEqual(trace['optimizer_steps'], 0)
        self.assertEqual(trace['training_batches'], 0)
        self.assertEqual(trace['terminal_lr'], 2e-5)

    def test_small_miou_is_observation_only(self):
        trainer = Trainer.__new__(Trainer)
        trainer.logger, trainer.writer = Mock(), Mock()
        trainer._metric_epoch = 12
        class_iou = torch.arange(20).float() / 20
        original = class_iou.clone()
        with tempfile.TemporaryDirectory() as logdir:
            trainer.log = logdir
            trainer._record_validation_metrics(0.8, 0.4, 1.5, class_iou)
            record = json.loads((Path(logdir) / 'validation_metrics.jsonl').read_text())
        self.assertEqual(record['small_class_ids'], [2, 3, 6, 7, 8, 18, 19])
        self.assertEqual(record['small_miou'], class_iou[[2, 3, 6, 7, 8, 18, 19]].mean().item())
        self.assertEqual((record['accuracy'], record['miou'], record['loss']), (0.8, 0.4, 1.5))
        self.assertTrue(torch.equal(original, class_iou))
        trainer.writer.add_scalar.assert_called_once_with('validating/small_mIoU', record['small_miou'], 12)

    def test_ema_copies_fixed_buffer_exactly_and_keeps_h2_weight_update(self):
        trainer = Trainer.__new__(Trainer)
        trainer.model = nn.Module()
        trainer.model.local_context = Context()
        trainer.use_ema, trainer.ema_decay = True, 0.99
        trainer._build_ema_model()
        initial = trainer.ema_model.local_context.conv.conv.weight.detach().clone()
        with torch.no_grad():
            trainer.model.local_context.conv.conv.weight.add_(1)
            trainer.ema_model.local_context.fixed_alpha.fill_(0.5)
        expected = initial.mul(0.99).add(trainer.model.local_context.conv.conv.weight.detach(), alpha=0.01)
        trainer._update_ema()
        self.assertTrue(torch.equal(expected, trainer.ema_model.local_context.conv.conv.weight))
        self.assertTrue(torch.equal(trainer.model.local_context.fixed_alpha, trainer.ema_model.local_context.fixed_alpha))
        self.assertFalse(any(p.requires_grad for p in trainer.ema_model.parameters()))

    def test_from_scratch_guard_precedes_dataset_and_model_loading(self):
        for option in ('pretrained', 'resume'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, 'must start from scratch'):
                Trainer(None, None, None, None, None, **{option: 'do-not-open.path'})

    def test_cli_and_existing_log_guard_do_not_start_training(self):
        help_result = subprocess.run([sys.executable, '-B', 'train_pointnet_only_fixedalpha12.py', '--help'],
                                     cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn('--smoke_batches', help_result.stdout)
        with tempfile.TemporaryDirectory() as logdir:
            sentinel = Path(logdir) / 'untouched.txt'
            sentinel.write_text('keep')
            command = [sys.executable, '-B', 'train_pointnet_only_fixedalpha12.py',
                       '--dataset', 'SemanticKitti', '--arch_cfg', 'config/arch/sjnet_pointnet17_fixedalpha12.yaml',
                       '--log', logdir]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('Log path already exists', result.stderr)
            self.assertEqual(sentinel.read_text(), 'keep')
            self.assertEqual(list(Path(logdir).iterdir()), [sentinel])


if __name__ == '__main__':
    unittest.main()
