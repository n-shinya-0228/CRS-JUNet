"""H4 alpha math, leakage, stage modes/gradients, buffers, and H2 recipe parity."""

import ast
import copy
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
import yaml

from lib.models.SJNet3_PointNetOnly import RingConv2d
from lib.models.SJNet3_PointNetOnly_Local3x3 import SJNet3_PointNetOnly_Local3x3 as H2
from lib.models.SJNet3_PointNetOnly_ClassAlpha import (
    CLASS_ALPHA, ClasswisePointNetLocalContext, SJNet3_PointNetOnly_ClassAlpha as H4,
)
from lib.utils.classalpha_stats import AlphaMapStats


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib/trainer'))
from trainer_PointNetOnly_ClassAlpha import Trainer
import trainer_PointNetOnly_ClassAlpha as training


def alpha_model(mode='soft'):
    model = H4.__new__(H4)
    nn.Module.__init__(model)
    model.in_channels = 17
    model.alpha_mode = mode
    model.register_buffer('class_alpha', torch.tensor(CLASS_ALPHA))
    return model


class AlphaMathTests(unittest.TestCase):
    def test_exact_fixed_table_and_checkpoint_roundtrip(self):
        expected = [1.2, 1.0, 1.6, 1.2, 1.6, 1.6, 0.6, 0.8, 1.2, 0.8,
                    0.6, 0.8, 1.6, 1.1, 1.6, 1.6, 1.0, 1.6, 1.3, 1.3]
        model = alpha_model()
        self.assertEqual(list(CLASS_ALPHA), expected)
        torch.testing.assert_close(model.class_alpha, torch.tensor(expected), rtol=0, atol=0)
        self.assertIn('class_alpha', dict(model.named_buffers()))
        self.assertNotIn('class_alpha', dict(model.named_parameters()))
        self.assertFalse(model.class_alpha.requires_grad)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = alpha_model()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(model.class_alpha, restored.class_alpha, rtol=0, atol=0)

    def test_hard_lookup_for_every_class(self):
        logits = torch.full((1, 20, 1, 20), -100.0, requires_grad=True)
        with torch.no_grad():
            for c in range(20):
                logits[0, c, 0, c] = 100
        out = alpha_model('hard').alpha_from_logits(logits)
        torch.testing.assert_close(out.flatten(), torch.tensor(CLASS_ALPHA), rtol=0, atol=0)
        self.assertEqual(out.shape, (1, 1, 1, 20))
        self.assertFalse(out.requires_grad)

    def test_soft_hand_calculation_and_all_twenty_probabilities(self):
        probs = torch.zeros(1, 20, 1, 1)
        probs[:, 1] = 0.7
        probs[:, 6] = 0.3
        out = alpha_model().alpha_from_logits(probs.log())
        self.assertAlmostEqual(out.item(), 0.88, places=6)
        out = alpha_model().alpha_from_logits(torch.zeros_like(probs))
        self.assertAlmostEqual(out.item(), sum(CLASS_ALPHA) / 20, places=6)

    def test_soft_one_hot_equals_hard(self):
        logits = torch.full((1, 20, 1, 1), -float('inf'))
        logits[:, 6] = 0
        torch.testing.assert_close(alpha_model().alpha_from_logits(logits),
                                   alpha_model('hard').alpha_from_logits(logits), rtol=0, atol=0)

    def test_global_and_soft_bounds_and_detachment(self):
        logits = torch.randn(2, 20, 3, 4, requires_grad=True)
        for mode in ('soft', 'hard', 'global'):
            out = alpha_model(mode).alpha_from_logits(logits)
            self.assertFalse(out.requires_grad)
            self.assertIsNone(out.grad_fn)
            self.assertGreaterEqual(out.min().item(), 0.6 - 1e-6)
            self.assertLessEqual(out.max().item(), 1.6 + 1e-6)
            if mode == 'global':
                torch.testing.assert_close(out, torch.full_like(out, 1.2), rtol=0, atol=0)


class ContextTests(unittest.TestCase):
    def test_mask_broadcast_and_unchanged_polar_padding(self):
        block = ClasswisePointNetLocalContext()
        self.assertIs(type(block.conv), RingConv2d)
        self.assertEqual(sum(p.numel() for p in block.parameters()), 2336)
        self.assertFalse(block.norm.track_running_stats)
        x = torch.randn(2, 16, 8, 16)
        mask = (torch.rand(2, 1, 8, 16) > 0.4).float()
        alpha = torch.rand_like(mask) + 0.6
        expected = (x * mask + alpha * block.act(block.norm(block.conv(x * mask)))) * mask
        out = block(x, mask, alpha)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        self.assertEqual((out * (1 - mask)).abs().max().item(), 0.0)
        torch.testing.assert_close(out, block(x + 1000 * (1 - mask), mask, alpha), rtol=0, atol=0)
        with torch.no_grad():
            block.conv.conv.weight.zero_()
            block.conv.conv.weight[0, 0].fill_(1)
        impulse = torch.zeros_like(x)
        impulse[0, 0, 0, -1] = 1
        ring = block.conv(impulse)
        self.assertEqual(ring[0, 0, 0, 0].item(), 1)
        self.assertEqual(ring[0, 0, -1, 0].item(), 0)


class StageModeTests(unittest.TestCase):
    def setUp(self):
        self.model = alpha_model()
        self.model.probe_norm = nn.BatchNorm2d(16)
        self.model.probe_drop = nn.Dropout2d(0.5)
        self.x = torch.randn(2, 17, 8, 16)
        self.calls = []

        def stage(x, alpha):
            feature = self.model.probe_drop(self.model.probe_norm(x[:, :16]))
            self.calls.append((self.model.training, torch.is_grad_enabled(),
                               self.model.probe_drop.training, alpha.detach().clone()))
            return {'logits': torch.cat((feature, feature[:, :4]), dim=1)}

        self.stage = stage

    def test_only_stage2_updates_norm_and_global_keeps_two_stages(self):
        for mode in ('soft', 'hard', 'global'):
            with self.subTest(mode=mode):
                self.model.alpha_mode = mode
                self.model.train()
                self.calls.clear()
                before = self.model.probe_norm.num_batches_tracked.item()
                with patch.object(self.model, '_forward_stage', side_effect=self.stage):
                    out = self.model(self.x)
                self.assertEqual(len(self.calls), 2)
                self.assertEqual(self.calls[0][:3], (False, False, False))
                self.assertEqual(self.calls[1][:3], (True, True, True))
                torch.testing.assert_close(self.calls[0][3], torch.full_like(self.calls[0][3], 1.2))
                self.assertEqual(self.model.probe_norm.num_batches_tracked.item() - before, 1)
                self.assertFalse(out['stage1_logits'].requires_grad)
                self.assertFalse(out['alpha_map'].requires_grad)
                self.assertTrue(out['logits'].requires_grad)

    def test_mixed_module_modes_and_exception_are_restored(self):
        self.model.train()
        self.model.probe_drop.eval()
        expected = [m.training for m in self.model.modules()]
        with patch.object(self.model, '_forward_stage', side_effect=self.stage):
            self.model(self.x)
        self.assertEqual([m.training for m in self.model.modules()], expected)
        self.assertFalse(self.calls[1][2])
        with patch.object(self.model, '_forward_stage', side_effect=RuntimeError('stage1 test failure')):
            with self.assertRaisesRegex(RuntimeError, 'stage1 test failure'):
                self.model(self.x)
        self.assertEqual([m.training for m in self.model.modules()], expected)

    def test_amp_stage1_weight_casts_do_not_disable_stage2_gradients(self):
        self.model.train()
        self.model.probe_conv = nn.Conv2d(17, 20, 1)
        def stage(x, alpha):
            return {'logits': self.model.probe_conv(x)}
        with patch.object(self.model, '_forward_stage', side_effect=stage):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                out = self.model(self.x)
            out['logits'].float().square().mean().backward()
        grad = self.model.probe_conv.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0)


class FullModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(0)
        cls.model = H4(drop=0.3)
        # Unchanged ASPP circular dilation requires width/16 >= 18.
        cls.x = torch.randn(2, 17, 32, 320)
        cls.x[:, 16:] = (cls.x[:, 16:] > 0).float()

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.set_num_threads(cls.previous_threads)

    def test_parameter_count_weights_and_h2_single_stage_equivalence(self):
        torch.manual_seed(0)
        h2 = H2(drop=0.3).eval()
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 28873322)
        self.assertEqual(self.model.state_dict().keys() - h2.state_dict().keys(), {'class_alpha'})
        for name, value in h2.state_dict().items():
            torch.testing.assert_close(value, self.model.state_dict()[name], rtol=0, atol=0)
        self.model.eval()
        with torch.no_grad():
            expected = h2(self.x)
            actual = self.model._forward_stage(self.x, torch.ones_like(self.x[:, :1]))
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)

    def test_ground_truth_changes_only_loss_in_all_modes(self):
        self.model.eval()
        labels_a = torch.ones(2, 32, 320, dtype=torch.long)
        labels_b = torch.full_like(labels_a, 6)
        for mode in ('soft', 'hard', 'global'):
            self.model.alpha_mode = mode

            def evaluate(labels):
                torch.manual_seed(10)
                with torch.no_grad():
                    out = self.model(self.x)
                    loss = F.cross_entropy(out['logits'], labels)
                return out, loss

            a, loss_a = evaluate(labels_a)
            b, loss_b = evaluate(labels_b)
            for key in ('stage1_logits', 'alpha_map', 'logits'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertNotEqual(loss_a.item(), loss_b.item())
        self.model.alpha_mode = 'soft'

    def test_stage2_backpropagates_to_context_and_backbone(self):
        self.model.train()
        self.model.alpha_mode = 'soft'
        self.model.zero_grad(set_to_none=True)
        out = self.model(self.x)
        self.assertFalse(out['stage1_logits'].requires_grad)
        self.assertIsNone(out['stage1_logits'].grad_fn)
        self.assertFalse(out['alpha_map'].requires_grad)
        self.assertTrue(out['logits'].requires_grad)
        F.cross_entropy(out['logits'], torch.ones(2, 32, 320, dtype=torch.long)).backward()
        for parameter in (self.model.local_context.conv.conv.weight,
                          self.model.stem_feat.c3x3.conv.weight,
                          self.model.final_logits.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)
        self.model.zero_grad(set_to_none=True)


class DiagnosticsTests(unittest.TestCase):
    def test_masked_statistics_histogram_and_hard_usage(self):
        stats = AlphaMapStats('hard')
        logits = torch.zeros(1, 20, 1, 4)
        logits[:, 6, :, 0] = 2
        logits[:, 2, :, 1] = 2
        alpha = torch.tensor([[[[0.6, 1.6, 10., 20.]]]])
        stats.update(alpha, torch.tensor([[[[1, 1, 0, 0]]]]), logits)
        report = stats.summary()
        self.assertEqual(report['observed_cells'], 2)
        self.assertAlmostEqual(report['mean'], 1.1, places=6)
        self.assertAlmostEqual(report['std'], 0.5, places=6)
        self.assertEqual(report['alpha_usage_pct']['0.6'], 50)
        self.assertEqual(report['alpha_usage_pct']['1.6'], 50)
        self.assertAlmostEqual(sum(report['histogram_pct'].values()), 100)
        self.assertEqual(AlphaMapStats('soft').summary()['mean'], None)

    def test_ema_copies_fixed_table_exactly(self):
        t = Trainer.__new__(Trainer)
        t.model = alpha_model()
        t.model.weight = nn.Parameter(torch.tensor(2.0))
        t.ema_model = copy.deepcopy(t.model)
        t.use_ema, t.ema_decay = True, 0.99
        with torch.no_grad():
            t.ema_model.weight.zero_()
            t.ema_model.class_alpha.zero_()
        t._update_ema()
        torch.testing.assert_close(t.ema_model.class_alpha, t.model.class_alpha, rtol=0, atol=0)
        self.assertAlmostEqual(t.ema_model.weight.item(), 0.02, places=7)


class RecipeParityTests(unittest.TestCase):
    def test_complete_config_matches_h2_except_h4_model_fields(self):
        old = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_local3x3.yaml').read_text())
        new = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_classalpha.yaml').read_text())
        old['model'].update(name=H4.__name__, alpha_mode='soft')
        self.assertEqual(old, new)

    def test_loss_and_training_loop_exactly_match_h2(self):
        def methods(path):
            tree = ast.parse((ROOT / path).read_text())
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Trainer')
            return {n.name: ast.dump(n) for n in cls.body if isinstance(n, ast.FunctionDef)}
        old = methods('lib/trainer/trainer_PointNetOnly_Local3x3.py')
        new = methods('lib/trainer/trainer_PointNetOnly_ClassAlpha.py')
        for name in ('train_epoch', '_mix_losses', '_focal_loss_map', '_compute_boundary_gt', '_build_ema_model'):
            self.assertEqual(old[name], new[name], name)
        old_source = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        new_source = (ROOT / 'lib/trainer/trainer_PointNetOnly_ClassAlpha.py').read_text()
        for begin, end in (('        # Optimizer', '        # (optional) resume'),
                           ('        # Class weights', '        # Model')):
            self.assertEqual(old_source.split(begin)[1].split(end)[0],
                             new_source.split(begin)[1].split(end)[0])
        for name in ('FocalLoss', 'SobelFilter'):
            def definition(source):
                return ast.dump(next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == name))
            self.assertEqual(definition(old_source), definition(new_source))

    def test_checkpoints_and_epoch_loop_are_h2_code_except_epoch_log_index(self):
        old = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        new = (ROOT / 'lib/trainer/trainer_PointNetOnly_ClassAlpha.py').read_text()
        new = new.replace('            self._alpha_epoch = epoch\n', '')
        def train_method(source):
            cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'Trainer')
            return ast.dump(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'train'))
        self.assertEqual(train_method(old), train_method(new))


class EntryTests(unittest.TestCase):
    def test_cli_mode_overrides_are_saved_without_constructing_a_real_trainer(self):
        for mode in ('soft', 'hard', 'global'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / 'mock_cli_only'
                argv = [str(ROOT / 'train_pointnet_only_classalpha.py'),
                        '--dataset', 'SemanticKitti',
                        '--arch_cfg', str(ROOT / 'config/arch/sjnet_pointnet17_classalpha.yaml'),
                        '--log', str(log), '--alpha_mode', mode]
                with patch.object(training, 'Trainer') as trainer, patch('loguru.logger'), patch.object(sys, 'argv', argv):
                    runpy.run_path(argv[0], run_name='__main__')
                self.assertEqual(trainer.call_args.args[0]['model']['alpha_mode'], mode)
                self.assertEqual(yaml.safe_load((log / 'arch_cfg.yaml').read_text())['model']['alpha_mode'], mode)
                trainer.return_value.train.assert_called_once_with()

    def test_invalid_initialization_smoke_and_existing_logs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'must_not_be_created'
            argv = [str(ROOT / 'train_pointnet_only_classalpha.py'), '--dataset', 'SemanticKitti',
                    '--arch_cfg', 'config/arch/sjnet_pointnet17_classalpha.yaml', '--log', str(log)]
            for extra in (['--resume', 'some_checkpoint'], ['--pretrained', 'some_checkpoint'],
                          ['--smoke_batches', '1'], ['--smoke_train_only']):
                with self.subTest(extra=extra), patch.object(sys, 'argv', argv + extra), patch('sys.stderr', new_callable=io.StringIO):
                    with self.assertRaises(SystemExit) as error:
                        runpy.run_path(argv[0], run_name='__main__')
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse(log.exists())
            log.mkdir()
            with patch.object(sys, 'argv', argv), patch('sys.stderr', new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as error:
                    runpy.run_path(argv[0], run_name='__main__')
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
