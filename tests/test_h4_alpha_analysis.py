"""H4 frozen-checkpoint analysis: common Stage1, alpha math, integrity and statistics."""

import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import analyze_h4_alpha as analysis


def lookup_model():
    model = analysis.SJNet3_PointNetOnly_ClassAlpha.__new__(analysis.SJNet3_PointNetOnly_ClassAlpha)
    nn.Module.__init__(model)
    model.alpha_mode = 'soft'
    model.register_buffer('class_alpha', torch.tensor(analysis.CLASS_ALPHA))
    return model.eval()


class AlphaMathTests(unittest.TestCase):
    def test_global_hard_soft_math_and_mode_restoration(self):
        model = lookup_model()
        probabilities = torch.zeros(1, 20, 1, 1)
        probabilities[:, 1], probabilities[:, 6] = 0.7, 0.3
        logits = probabilities.log()
        self.assertEqual(analysis.alpha_for_mode(model, logits, 'global1.0').item(), 1)
        self.assertAlmostEqual(analysis.alpha_for_mode(model, logits, 'global1.2').item(), 1.2)
        self.assertEqual(analysis.alpha_for_mode(model, logits, 'hard').item(), 1)
        self.assertAlmostEqual(analysis.alpha_for_mode(model, logits, 'soft').item(), 0.88, places=6)
        self.assertEqual(model.alpha_mode, 'soft')

    def test_every_hard_class_and_soft_bounds(self):
        model = lookup_model()
        logits = torch.full((1, 20, 1, 20), -float('inf'))
        for c in range(20):
            logits[0, c, 0, c] = 0
        hard = analysis.alpha_for_mode(model, logits, 'hard')
        torch.testing.assert_close(hard.flatten(), model.class_alpha, rtol=0, atol=0)
        torch.testing.assert_close(analysis.alpha_for_mode(model, logits, 'soft'), hard, rtol=0, atol=0)
        for mode in ('hard', 'soft'):
            alpha = analysis.alpha_for_mode(model, torch.randn(2, 20, 8, 16), mode)
            self.assertGreaterEqual(alpha.min().item(), 0.6 - 1e-6)
            self.assertLessEqual(alpha.max().item(), 1.6 + 1e-6)
            self.assertFalse(alpha.requires_grad)

    def test_generation_interfaces_have_no_ground_truth_argument(self):
        import inspect
        for function in (analysis.shared_stage1, analysis.alpha_for_mode, analysis.stage2_predictions):
            self.assertNotIn('labels', inspect.signature(function).parameters)
            self.assertNotIn('ground_truth', inspect.signature(function).parameters)


class StreamingStatisticsTests(unittest.TestCase):
    def test_histogram_interior_boundaries_and_final_endpoint_count_once(self):
        alpha = torch.tensor([[[[round(0.6 + i / 10, 1) for i in range(11)]]]])
        stats = analysis.AlphaStatistics('cpu')
        stats.update(alpha, torch.ones(1, 1, 11, dtype=torch.long), torch.ones_like(alpha))
        out = stats.result()
        self.assertEqual(out['histogram'], [1] * 9 + [2])
        self.assertEqual(sum(out['histogram']), 11)
        self.assertEqual(out['overall']['count'], 11)
        self.assertEqual(out['by_gt'][1]['count'], 11)
        for key, q in (('p25', 0.25), ('median', 0.5), ('p75', 0.75)):
            expected = np.quantile(alpha.flatten().numpy(), q)
            self.assertLessEqual(abs(out['overall'][key] - expected), 0.000051)

    def test_observation_mask_invalid_gt_and_unlabeled_are_separate(self):
        stats = analysis.AlphaStatistics('cpu')
        alpha = torch.tensor([[[[0.6, 1.6, 1.0, 1.2]]]])
        labels = torch.tensor([[[6, 6, 0, 255]]])
        mask = torch.tensor([[[[1, 0, 1, 1]]]])
        stats.update(alpha, labels, mask)
        out = stats.result()
        self.assertEqual(out['overall']['count'], 3)
        self.assertEqual(out['by_gt'][6]['count'], 1)
        self.assertEqual(out['by_gt'][0]['count'], 1)
        self.assertEqual(out['by_gt'][2]['count'], 0)
        self.assertIsNone(out['by_gt'][2]['mean'])

    def test_streaming_partitions_equal_single_update(self):
        alpha = torch.tensor([[[[0.7, 1.0, 1.2, 1.5]]]])
        labels = torch.tensor([[[2, 6, 2, 6]]])
        mask = torch.ones_like(alpha)
        whole, split = analysis.AlphaStatistics('cpu'), analysis.AlphaStatistics('cpu')
        whole.update(alpha, labels, mask)
        for i in range(4):
            split.update(alpha[..., i:i+1], labels[..., i:i+1], mask[..., i:i+1])
        self.assertEqual(whole.result(), split.result())

    def test_stage1_confusion_orientation_recall_and_gt_probability(self):
        logits = torch.zeros(1, 20, 1, 3)
        logits[0, 6, 0, :2] = 2
        logits[0, 2, 0, 2] = 2
        labels = torch.tensor([[[6, 2, 2]]])
        stats = analysis.Stage1Statistics('cpu')
        stats.update(logits, labels, torch.ones(1, 1, 1, 3))
        out = stats.result()
        self.assertEqual(out['confusion_gt_rows_pred_columns'][2][6], 1)
        self.assertEqual(out['confusion_gt_rows_pred_columns'][2][2], 1)
        self.assertEqual(out['by_gt'][2]['recall'], 0.5)
        expected = torch.softmax(logits, dim=1)[0, 2, 0, 1:].mean().item()
        self.assertAlmostEqual(out['by_gt'][2]['mean_gt_probability'], expected, places=7)

    def test_reproduction_gate_requires_all_frames_and_close_metrics(self):
        record = dict(validation_miou=analysis.EXPECTED_MIOU, validation_accuracy=analysis.EXPECTED_ACCURACY)
        values = dict(miou=analysis.EXPECTED_MIOU, accuracy=analysis.EXPECTED_ACCURACY)
        self.assertTrue(analysis.reproduction_check(values, record, 4071)['passed'])
        self.assertFalse(analysis.reproduction_check(values, record, 4)['passed'])
        tiny_difference = dict(values, miou=values['miou'] - 3.8e-6)
        self.assertTrue(analysis.reproduction_check(tiny_difference, record, 4071)['passed'])
        self.assertFalse(analysis.reproduction_check(tiny_difference, record, 4071, tolerance=1e-6)['passed'])
        values['miou'] += 0.01
        self.assertFalse(analysis.reproduction_check(values, record, 4071)['passed'])

    def test_existing_evaluator_aggregates_full_confusion_before_iou(self):
        evaluator = analysis.iouEval(20, torch.device('cpu'), [0])
        for predicted, gt in (([1, 1, 0], [1, 2, 0]), ([2, 2, 2], [2, 1, 2])):
            evaluator.addBatch(torch.tensor(predicted), torch.tensor(gt))
        result = analysis.metrics_result(evaluator, 3.0, 6)
        self.assertAlmostEqual(result['per_class_iou'][1], 1 / 3)
        self.assertAlmostEqual(result['per_class_iou'][2], 2 / 4)
        self.assertAlmostEqual(result['miou'], (1 / 3 + 2 / 4) / 19)


class FrozenCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.model, cls.arch, cls.data, cls.metadata = analysis.load_best_model(device='cpu')
        generator = torch.Generator().manual_seed(4)
        cls.x = torch.randn(2, 17, 32, 320, generator=generator)
        cls.x[:, 16:] = (cls.x[:, 16:] > 0).float()
        cls.initial_digest = analysis.model_digest(cls.model)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.set_num_threads(cls.threads)

    def test_best_epoch_ema_and_fixed_table_are_verified(self):
        self.assertEqual(self.metadata['epoch'], 11)
        self.assertEqual(self.metadata['selected_state_dict'], 'model_ema')
        self.assertTrue(self.metadata['model_key_equals_ema'])
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        torch.testing.assert_close(self.model.class_alpha, torch.tensor(analysis.CLASS_ALPHA), rtol=0, atol=0)

    def test_common_stage1_once_same_weights_four_modes_and_global12_identity(self):
        original = self.model._forward_stage
        with torch.inference_mode(), patch.object(self.model, '_forward_stage', wraps=original) as stage:
            first = analysis.shared_stage1(self.model, self.x)
            seen = []
            for mode, alpha, output in analysis.stage2_predictions(self.model, self.x, first):
                seen.append(mode)
                if mode == 'global1.2':
                    torch.testing.assert_close(first, output['logits'], rtol=0, atol=0)
                self.assertFalse(output['logits'].requires_grad)
                self.assertEqual(analysis.model_digest(self.model), self.initial_digest)
            self.assertEqual(stage.call_count, 5)
            self.assertEqual(set(seen), set(analysis.MODES))
            torch.testing.assert_close(stage.call_args_list[0].args[1], torch.full_like(self.x[:, :1], 1.2))

    def test_changing_only_gt_keeps_stage1_alpha_stage2_identical(self):
        def run(labels):
            with torch.inference_mode():
                first = analysis.shared_stage1(self.model, self.x)
                predictions, losses = {}, {}
                for mode, alpha, output in analysis.stage2_predictions(self.model, self.x, first):
                    predictions[mode] = (alpha.clone(), output['logits'].clone())
                    losses[mode] = F.cross_entropy(output['logits'], labels).item()
            return first, predictions, losses
        a = run(torch.ones(2, 32, 320, dtype=torch.long))
        b = run(torch.full((2, 32, 320), 6, dtype=torch.long))
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        for mode in analysis.MODES:
            for x, y in zip(a[1][mode], b[1][mode]):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            self.assertNotEqual(a[2][mode], b[2][mode])
        self.assertEqual(analysis.model_digest(self.model), self.initial_digest)

    def test_loss_reuses_existing_mix_method_and_epoch11_coefficients(self):
        context = analysis.build_loss_context(self.arch, self.data, 'cpu', 11)
        self.assertIs(context._mix_losses.__func__, analysis.Trainer._mix_losses)
        self.assertEqual((context.w_aux2, context.w_aux4, context.w_aux8), (0.3, 0.15, 0.1))
        self.assertEqual((context.w_lovasz, context.w_boundary), (0.5, 0.2))

    def test_shared_soft_path_exactly_matches_original_h4_forward(self):
        with torch.inference_mode():
            reference = self.model(self.x)
            first = analysis.shared_stage1(self.model, self.x)
            alpha = analysis.alpha_for_mode(self.model, first, 'soft')
            outputs = self.model._forward_stage(self.x, alpha)
        torch.testing.assert_close(reference['stage1_logits'], first, rtol=0, atol=0)
        torch.testing.assert_close(reference['alpha_map'], alpha, rtol=0, atol=0)
        for key, value in outputs.items():
            torch.testing.assert_close(reference[key], value, rtol=0, atol=0)


class AnalysisSafetyTests(unittest.TestCase):
    def test_program_never_calls_backward_optimizer_step_or_trainer_constructor(self):
        tree = ast.parse((analysis.ROOT / 'analyze_h4_alpha.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, ('backward', 'step'))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, 'Trainer')

    def test_completed_full_validation_reproduces_best_when_artifact_exists(self):
        path = analysis.OUTPUT_DIR / 'analysis_results.json'
        if not path.exists():
            self.skipTest('Full GPU evaluation artifact is produced after unit/smoke checks')
        result = json.loads(path.read_text())
        self.assertEqual(result['frames'], 4071)
        self.assertEqual(result['status'], 'confirmed')
        self.assertTrue(result['reproduction']['passed'])
        self.assertTrue(result['weights_unchanged'])


if __name__ == '__main__':
    unittest.main()
