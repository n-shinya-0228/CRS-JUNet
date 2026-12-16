"""H3/H2 recipe parity and gated Local Context checks."""

import ast
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
import yaml

from lib.models.SJNet3_PointNetOnly import RingConv2d
from lib.models.SJNet3_PointNetOnly_Local3x3 import PointNetLocalContext, SJNet3_PointNetOnly_Local3x3 as H2
from lib.models.SJNet3_PointNetOnly_GatedLocal3x3 import GatedPointNetLocalContext, SJNet3_PointNetOnly_GatedLocal3x3 as H3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib/trainer'))
training = importlib.import_module('trainer_PointNetOnly_GatedLocal3x3')


def arch_config():
    return yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_gated_local3x3.yaml').read_text())


class GatedContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.block = GatedPointNetLocalContext()
        self.x = torch.randn(2, 16, 8, 16)
        self.mask = (torch.rand(2, 1, 8, 16) > 0.3).float()

    def test_scalar_one_and_single_reused_ring(self):
        alpha = self.block.context_scale
        self.assertEqual(alpha.shape, torch.Size([]))
        self.assertEqual(alpha.item(), 1.0)
        self.assertTrue(alpha.requires_grad)
        self.assertIs(type(self.block.conv), RingConv2d)
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in self.block.modules()), 1)
        self.assertEqual(self.block.conv.conv.weight.shape, (16, 16, 3, 3))
        self.assertEqual(sum(p.numel() for p in self.block.parameters()), 2337)

    def test_h2_h3_initial_outputs_exactly_equal(self):
        h2 = PointNetLocalContext()
        h2.load_state_dict({k: v for k, v in self.block.state_dict().items() if k != 'context_scale'})
        before = self.x.clone()
        a, b = h2(self.x, self.mask), self.block(self.x, self.mask)
        diff = (a - b).abs().max().item()
        self.assertEqual(diff, 0.0)
        torch.testing.assert_close(before, self.x, rtol=0, atol=0)
        print(f'H2/H3 initial Local Context max absolute difference: {diff}', flush=True)

    def test_unconstrained_gate_and_mask_semantics(self):
        for value in (0.0, -2.0, 2.0):
            with self.subTest(alpha=value), torch.no_grad():
                self.block.context_scale.fill_(value)
                masked = self.x * self.mask
                context = self.block.act(self.block.norm(self.block.conv(masked)))
                expected = (masked + value * context) * self.mask
                out = self.block(self.x, self.mask)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                self.assertEqual((out * (1 - self.mask)).abs().max().item(), 0.0)
                altered = self.x + (1 - self.mask) * 1000
                torch.testing.assert_close(out, self.block(altered, self.mask), rtol=0, atol=0)
        self.assertEqual(self.block(self.x, torch.zeros_like(self.mask)).abs().max().item(), 0.0)

    def test_both_gradients_are_finite_nonzero_and_weights_update(self):
        cfg = arch_config()['train']
        optimizer = torch.optim.AdamW(self.block.parameters(), lr=cfg['lr'], weight_decay=cfg['w_decay'])
        params = [self.block.context_scale, self.block.conv.conv.weight]
        before = [p.detach().clone() for p in params]
        self.block(self.x, self.mask).square().mean().backward()
        for p in params:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)
        optimizer.step()
        for old, p in zip(before, params):
            self.assertFalse(torch.equal(old, p))


class ParityTests(unittest.TestCase):
    def test_only_one_parameter_added_and_other_initial_weights_identical(self):
        torch.manual_seed(0)
        h2 = H2(drop=0.3)
        torch.manual_seed(0)
        h3 = H3(drop=0.3)
        counts = [sum(p.numel() for p in model.parameters()) for model in (h2, h3)]
        self.assertEqual(counts, [28873322, 28873323])
        self.assertEqual(h3.state_dict().keys() - h2.state_dict().keys(), {'local_context.context_scale'})
        alpha = h3.local_context.context_scale
        self.assertEqual(alpha.shape, torch.Size([]))
        self.assertEqual(alpha.item(), 1.0)
        self.assertTrue(alpha.requires_grad)
        for key, value in h2.state_dict().items():
            torch.testing.assert_close(value, h3.state_dict()[key], rtol=0, atol=0)
        print(f'H2/H3 parameter counts: {counts}; delta=1', flush=True)

    def test_model_ast_only_changes_scalar_and_names(self):
        old = (ROOT / 'lib/models/SJNet3_PointNetOnly_Local3x3.py').read_text()
        new = (ROOT / 'lib/models/SJNet3_PointNetOnly_GatedLocal3x3.py').read_text()
        old = old.replace('SJNet3_PointNetOnly_Local3x3', 'SJNet3_PointNetOnly_GatedLocal3x3')
        old = old.replace('PointNetLocalContext', 'GatedPointNetLocalContext')
        old = old.replace('        self.act = nn.ReLU(inplace=True)',
                          '        self.act = nn.ReLU(inplace=True)\n        self.context_scale = nn.Parameter(torch.tensor(1.0))')
        old = old.replace('return (x + context) * mask', 'return (x + self.context_scale * context) * mask')
        def classes(src):
            return [ast.dump(n) for n in ast.parse(src).body if isinstance(n, ast.ClassDef)]
        self.assertEqual(classes(old), classes(new))

    def test_losses_training_batch_loop_ema_and_scheduler_unchanged(self):
        old = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        new = (ROOT / 'lib/trainer/trainer_PointNetOnly_GatedLocal3x3.py').read_text()
        def methods(src):
            cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'Trainer')
            return {n.name: ast.dump(n) for n in cls.body if isinstance(n, ast.FunctionDef)}
        a, b = methods(old), methods(new)
        for name in ('_mix_losses', '_focal_loss_map', '_compute_boundary_gt', '_build_ema_model', '_update_ema', 'train_epoch'):
            self.assertEqual(a[name], b[name], name)
        def scheduler(src):
            return src.split('        # Scheduler:')[1].split('        # (optional) resume')[0]
        self.assertEqual(scheduler(old), scheduler(new))

    def test_config_only_changes_model_name(self):
        old = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_local3x3.yaml').read_text())
        new = arch_config()
        old['model']['name'] = H3.__name__
        self.assertEqual(old, new)


class RecipeParityTests(unittest.TestCase):
    def test_complete_trainer_matches_h2_except_names_and_alpha_logging(self):
        old = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        new = (ROOT / 'lib/trainer/trainer_PointNetOnly_GatedLocal3x3.py').read_text()
        old = old.replace('SJNet3_PointNetOnly_Local3x3', 'SJNet3_PointNetOnly_GatedLocal3x3')
        old = old.replace('trainer_PointNetOnly_Local3x3', 'trainer_PointNetOnly_GatedLocal3x3')

        # Strip only the observation-only additions, then compare the entire module.
        class RemoveAlphaLogging(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                if node.name == '_log_context_scale':
                    return None
                return self.generic_visit(node)

            def visit_Expr(self, node):
                if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'self._log_context_scale':
                    return None
                return self.generic_visit(node)

            def visit_Assign(self, node):
                if [ast.unparse(t) for t in node.targets] == ['self._alpha_log_step']:
                    if ast.unparse(node.value) in ('self.start_epoch', 'epoch'):
                        return None
                return self.generic_visit(node)

        actual = RemoveAlphaLogging().visit(ast.parse(new))
        self.assertEqual(ast.dump(ast.parse(old)), ast.dump(actual))

    def test_entry_point_matches_h2_except_names(self):
        old = (ROOT / 'train_pointnet_only_local3x3.py').read_text()
        new = (ROOT / 'train_pointnet_only_gated_local3x3.py').read_text()
        for before, after in (
            ('train_pointnet_only_local3x3', 'train_pointnet_only_gated_local3x3'),
            ('trainer_PointNetOnly_Local3x3', 'trainer_PointNetOnly_GatedLocal3x3'),
            ('smoke_PointNetOnly_Local3x3', 'smoke_PointNetOnly_GatedLocal3x3'),
        ):
            old = old.replace(before, after)
        self.assertEqual(ast.dump(ast.parse(old)), ast.dump(ast.parse(new)))

    def test_no_lab_guard_or_early_stopping_remains(self):
        for name in ('prepare_arch', 'require_confirmed_scheduler', 'EarlyStopping'):
            self.assertFalse(hasattr(training, name), name)
        for key in ('scheduler_confirmation', 'smoke_h2_scheduler', 'early_stopping'):
            self.assertNotIn(key, arch_config()['train'])

    def test_formal_cli_accepts_recipe_with_trainer_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'mock_cli_only'
            argv = [str(ROOT / 'train_pointnet_only_gated_local3x3.py'),
                    '--dataset', 'SemanticKitti',
                    '--arch_cfg', str(ROOT / 'config/arch/sjnet_pointnet17_gated_local3x3.yaml'),
                    '--data_cfg', str(ROOT / 'config/labels/semantic-kitti.yaml'),
                    '--log', str(log)]
            # The real Trainer is never constructed and no training code is run.
            with patch.object(training, 'Trainer') as trainer, patch('loguru.logger'), patch.object(sys, 'argv', argv):
                runpy.run_path(argv[0], run_name='__main__')
            trainer.assert_called_once()
            self.assertEqual(trainer.call_args.args[0], arch_config())
            self.assertIsNone(trainer.call_args.args[5])
            self.assertIsNone(trainer.call_args.args[7])
            trainer.return_value.train.assert_called_once_with()
            trainer.return_value.writer.close.assert_called_once_with()
            self.assertEqual(yaml.safe_load((log / 'arch_cfg.yaml').read_text()), arch_config())

    def test_alpha_logging_distinguishes_online_and_ema(self):
        t = training.Trainer.__new__(training.Trainer)
        t.model = Mock(local_context=GatedPointNetLocalContext())
        t.ema_model = Mock(local_context=GatedPointNetLocalContext())
        t.multi_gpu = False
        t.use_ema = True
        t.logger, t.writer = Mock(), Mock()
        with torch.no_grad():
            t.ema_model.local_context.context_scale.fill_(0.9)
        t._log_context_scale('unit test', 3)
        tags = [call.args[0] for call in t.writer.add_scalar.call_args_list]
        self.assertEqual(tags, ['context_scale', 'context_scale_ema'])

    def test_removed_diagnostic_flag_is_rejected_before_creating_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'uncreated'
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'train_pointnet_only_gated_local3x3.py'),
                 '--dataset', 'SemanticKitti', '--arch_cfg', 'config/arch/sjnet_pointnet17_gated_local3x3.yaml',
                 '--log', str(log), '--smoke_h2_scheduler'],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Unrecognized arguments: --smoke_h2_scheduler', result.stderr)
            self.assertFalse(log.exists())


@unittest.skipUnless(os.environ.get('POINTNET_GATED_CUDA_TEST') == '1', 'Opt-in full-resolution GPU test')
class FullResolutionCudaTests(unittest.TestCase):
    def test_forward_and_initial_h2_equivalence(self):
        self.assertTrue(torch.cuda.is_available())
        torch.manual_seed(0)
        h2 = H2(drop=0.3).cuda().eval()
        torch.manual_seed(0)
        h3 = H3(drop=0.3).cuda().eval()
        x = torch.randn(2, 17, 512, 512, device='cuda')
        x[:, 16:17] = (torch.rand(2, 1, 512, 512, device='cuda') > 0.75).float()
        stats = dict(model_input_shape=list(x.shape), initial_alpha=h3.local_context.context_scale.item())
        def hook(module, args, output):
            feat, mask = args
            self.assertEqual(output.shape, (2, 16, 512, 512))
            outside = (output * (1 - mask)).abs().max().item()
            self.assertEqual(outside, 0.0)
            stats.update(context_input=list(feat.shape), mask=list(mask.shape),
                         context_output=list(output.shape), outside_mask_abs_max=outside)
        handle = h3.local_context.register_forward_hook(hook)
        try:
            with torch.no_grad():
                out2, out3 = h2(x), h3(x)
            stats['output_shapes'] = {}
            stats['h2_h3_output_max_abs_difference'] = {}
            for name in ('logits', 'aux2', 'aux4', 'aux8', 'boundary'):
                out = out3[name]
                self.assertEqual(out.shape, (2, 1 if name == 'boundary' else 20, 512, 512))
                self.assertTrue(torch.isfinite(out).all())
                delta = (out2[name] - out).abs().max().item()
                self.assertLessEqual(delta, 1e-6)
                stats['output_shapes'][name] = list(out.shape)
                stats['h2_h3_output_max_abs_difference'][name] = delta
            print(json.dumps(stats, indent=2), flush=True)
        finally:
            handle.remove()


if __name__ == '__main__':
    unittest.main()
