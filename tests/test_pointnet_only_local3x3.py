"""H2 block semantics, H1 parity, and opt-in full-resolution GPU forward."""

import ast
import json
import os
from pathlib import Path
import unittest

import torch
from torch import nn
import yaml

from lib.models import SJNet3_PointNetOnly as h1_module
from lib.models import SJNet3_PointNetOnly_Local3x3 as h2_module


ROOT = Path(__file__).resolve().parents[1]
H1 = h1_module.SJNet3_PointNetOnly
H2 = h2_module.SJNet3_PointNetOnly_Local3x3
Context = h2_module.PointNetLocalContext


class LocalContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.block = Context()
        self.features = torch.randn(2, 16, 8, 16)
        self.mask = (torch.rand(2, 1, 8, 16) > 0.4).float()

    def test_single_ring_conv_and_default_norm(self):
        self.assertIs(type(self.block.conv), h1_module.RingConv2d)
        convs = [m for m in self.block.modules() if isinstance(m, nn.Conv2d)]
        self.assertEqual(len(convs), 1)
        conv = convs[0]
        self.assertEqual(conv.weight.shape, (16, 16, 3, 3))
        self.assertEqual(conv.stride, (1, 1))
        self.assertEqual(conv.dilation, (1, 1))
        self.assertEqual(conv.groups, 1)
        self.assertIsNone(conv.bias)
        self.assertIs(type(self.block.norm), nn.InstanceNorm2d)
        self.assertTrue(self.block.norm.affine)
        self.assertFalse(self.block.norm.track_running_stats)
        self.assertIs(type(self.block.act), nn.ReLU)
        self.assertEqual(sum(p.numel() for p in self.block.parameters()), 2336)

    def test_residual_formula_and_mask(self):
        original = self.features.clone()
        masked = self.features * self.mask
        expected = (masked + self.block.act(self.block.norm(self.block.conv(masked)))) * self.mask
        actual = self.block(self.features, self.mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.features, original, rtol=0, atol=0)
        self.assertEqual(actual.shape, (2, 16, 8, 16))
        self.assertEqual((actual * (1 - self.mask)).abs().max().item(), 0.0)

    def test_empty_cell_values_cannot_contaminate_context(self):
        altered = self.features + 1000 * (1 - self.mask)
        torch.testing.assert_close(self.block(altered, self.mask), self.block(self.features, self.mask), rtol=0, atol=0)
        zeros = self.block(self.features, torch.zeros_like(self.mask))
        self.assertTrue(torch.isfinite(zeros).all())
        self.assertEqual(zeros.abs().max().item(), 0.0)

    def test_residual_preserves_signed_input_when_branch_is_zero(self):
        with torch.no_grad():
            self.block.conv.conv.weight.zero_()
        torch.testing.assert_close(self.block(self.features, self.mask), self.features * self.mask, rtol=0, atol=0)

    def test_polar_padding_wraps_only_azimuth(self):
        with torch.no_grad():
            self.block.conv.conv.weight.zero_()
            self.block.conv.conv.weight[0, 0].fill_(1)
        x = torch.zeros_like(self.features)
        x[0, 0, 0, -1] = 1
        out = self.block.conv(x)
        self.assertEqual(out[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(out[0, 0, 1, 0].item(), 1.0)
        self.assertEqual(out[0, 0, -1, 0].item(), 0.0)

    def test_local_conv_gets_nonzero_finite_gradient_and_update(self):
        optimizer = torch.optim.AdamW(self.block.parameters(), lr=0.003)
        before = self.block.conv.conv.weight.detach().clone()
        self.block(self.features, self.mask).square().mean().backward()
        grad = self.block.conv.conv.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(before, self.block.conv.conv.weight))


class H1ParityTests(unittest.TestCase):
    def test_shared_modules_are_reused_not_reimplemented(self):
        for name in ('RingConv2d', 'conv_bn_act', 'ResStage', 'ASPP', 'PolarCSWinBlock', 'LKA', 'UpBlock', 'UpBlock2'):
            self.assertIs(getattr(h1_module, name), getattr(h2_module, name))

    def test_backbone_code_is_unchanged(self):
        reference = (ROOT / 'lib/models/SJNet3_PointNetOnly.py').read_text()
        expected = reference.replace('SJNet3_PointNetOnly', 'SJNet3_PointNetOnly_Local3x3')
        expected = expected.replace(
            '        self.final_logits = nn.Conv2d(base_ch, nclasses, 1)',
            '        self.final_logits = nn.Conv2d(base_ch, nclasses, 1)\n'
            '        self.local_context = PointNetLocalContext(self.feature_channels)',
        )
        expected = expected.replace(
            '        m = x[:, self.feature_channels:self.in_channels, :, :]',
            '        m = x[:, self.feature_channels:self.in_channels, :, :]\n'
            '        feat_in = self.local_context(feat_in, m)',
        )
        actual = (ROOT / 'lib/models/SJNet3_PointNetOnly_Local3x3.py').read_text()
        def model_class(source):
            return next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == H2.__name__)
        self.assertEqual(ast.dump(model_class(expected)), ast.dump(model_class(actual)))

    def test_parameter_counts_and_identical_seeded_backbone(self):
        torch.manual_seed(0)
        old = H1(drop=0.3)
        torch.manual_seed(0)
        new = H2(drop=0.3)
        n1 = sum(p.numel() for p in old.parameters())
        n2 = sum(p.numel() for p in new.parameters())
        self.assertEqual((n1, n2, n2 - n1), (28870986, 28873322, 2336))
        new_state = new.state_dict()
        for name, tensor in old.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(tensor, new_state[name], rtol=0, atol=0)
        added = new_state.keys() - old.state_dict().keys()
        self.assertEqual(added, {'local_context.conv.conv.weight', 'local_context.norm.weight', 'local_context.norm.bias'})
        print(f'H1 parameters: {n1}; H2: {n2}; difference: {n2 - n1}', flush=True)

    def test_entire_trainer_is_unchanged_except_model_and_file_names(self):
        expected = (ROOT / 'lib/trainer/trainer_PointNetOnly.py').read_text()
        expected = expected.replace('trainer_PointNetOnly', 'trainer_PointNetOnly_Local3x3')
        expected = expected.replace('SJNet3_PointNetOnly', 'SJNet3_PointNetOnly_Local3x3')
        actual = (ROOT / 'lib/trainer/trainer_PointNetOnly_Local3x3.py').read_text()
        self.assertEqual(ast.dump(ast.parse(expected)), ast.dump(ast.parse(actual)))

    def test_entry_only_changes_imports_and_program_name(self):
        expected = (ROOT / 'train_pointnet_only.py').read_text()
        expected = expected.replace('train_pointnet_only.py', 'train_pointnet_only_local3x3.py')
        expected = expected.replace('from trainer_PointNetOnly import Trainer', 'from trainer_PointNetOnly_Local3x3 import Trainer')
        expected = expected.replace('from smoke_PointNetOnly import run_smoke_test', 'from smoke_PointNetOnly_Local3x3 import run_smoke_test')
        actual = (ROOT / 'train_pointnet_only_local3x3.py').read_text()
        self.assertEqual(ast.dump(ast.parse(expected)), ast.dump(ast.parse(actual)))

    def test_config_only_changes_model_name(self):
        old = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17.yaml').read_text())
        new = yaml.safe_load((ROOT / 'config/arch/sjnet_pointnet17_local3x3.yaml').read_text())
        old['model']['name'] = H2.__name__
        self.assertEqual(new, old)
        self.assertEqual(new['train']['batch_size'], 2)
        self.assertEqual(new['model']['in_channels'], 17)
        self.assertEqual(new['train']['copy_paste_prob'], 0.0)


@unittest.skipUnless(os.environ.get('POINTNET_LOCAL3X3_CUDA_TEST') == '1', 'Set POINTNET_LOCAL3X3_CUDA_TEST=1 for the full-resolution GPU test')
class FullResolutionCudaTests(unittest.TestCase):
    def test_dummy_model_forward(self):
        self.assertTrue(torch.cuda.is_available())
        torch.manual_seed(0)
        model = H2(drop=0.3).cuda().eval()
        x = torch.randn(2, 17, 512, 512, device='cuda')
        x[:, 16:17] = (torch.rand(2, 1, 512, 512, device='cuda') > 0.75).float()
        report = dict(input_shape=list(x.shape))

        def context_hook(module, args, refined):
            feature, mask = args
            self.assertEqual(feature.shape, (2, 16, 512, 512))
            self.assertEqual(mask.shape, (2, 1, 512, 512))
            self.assertEqual(refined.shape, feature.shape)
            self.assertTrue(torch.isfinite(refined).all())
            outside = (refined * (1 - mask)).abs().max().item()
            self.assertEqual(outside, 0.0)
            report.update(context_input_shape=list(feature.shape), mask_shape=list(mask.shape),
                          context_output_shape=list(refined.shape), outside_mask_abs_max=outside)

        handle = model.local_context.register_forward_hook(context_hook)
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                outputs = model(x)
            for name, out in outputs.items():
                channels = 1 if name == 'boundary' else 20
                self.assertEqual(out.shape, (2, channels, 512, 512))
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(set(outputs), {'logits', 'aux2', 'aux4', 'aux8', 'boundary'})
            torch.cuda.synchronize()
            report.update(output_shapes={k: list(v.shape) for k, v in outputs.items()},
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            print(json.dumps(report, indent=2), flush=True)
        finally:
            handle.remove()


if __name__ == '__main__':
    unittest.main()
