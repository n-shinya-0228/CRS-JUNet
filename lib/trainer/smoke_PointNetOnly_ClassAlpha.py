"""Bounded H4 checks and an isolated, unchanged-recipe H2 timing reference."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.models.SJNet3_PointNetOnly_ClassAlpha import CLASS_ALPHA
from smoke_PointNetOnly import check_sample, run_smoke_test as run_base_smoke
from lib.utils.classalpha_stats import AlphaMapStats


class IterationTimer:
    """Measure forward through optimizer completion, excluding loading and EMA."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.records = []
        self.handles = []

    def __enter__(self):
        def before_forward(model, args):
            if model.training and torch.is_grad_enabled():
                torch.cuda.synchronize()
                self.started = time.perf_counter()
                self.start_event = torch.cuda.Event(enable_timing=True)
                self.start_event.record()

        def after_step(optimizer, args, kwargs):
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            end_event.synchronize()
            self.records.append(dict(wall_seconds=time.perf_counter() - self.started,
                                     cuda_seconds=self.start_event.elapsed_time(end_event) / 1000.0))

        self.handles = [self.trainer.model.register_forward_pre_hook(before_forward),
                        self.trainer.optimizer.register_step_post_hook(after_step)]
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def summary(self):
        measured = self.records[1:] if len(self.records) > 1 else self.records
        seconds = sum(item['wall_seconds'] for item in measured) / len(measured)
        return dict(iterations=self.records, seconds_per_iteration=seconds,
                    scans_per_second=self.trainer.ARCH['train']['batch_size'] / seconds,
                    measured_iterations=len(measured), excluded_initial_iteration=len(self.records) > 1,
                    scope='instrumented model forward + loss + backward + optimizer; excludes DataLoader, EMA, metrics')


def run_smoke_test(trainer, batches, train_only=False):
    if train_only or batches != 3:
        raise ValueError('H4 smoke requires 3 training batches and 1 real validation batch')
    if trainer.ARCH['train']['batch_size'] != 2:
        raise ValueError('H4 smoke requires batch_size=2')
    report = dict(status='running', full_training_started=False, from_scratch=True,
                  alpha_mode=trainer.model.alpha_mode, class_alpha=list(CLASS_ALPHA),
                  fallback_ids=[0, 8], context_calls=[], gradients=[], forward_checks=[])
    report_path = Path(trainer.log) / 'classalpha_smoke_report.json'
    handles = []
    before_weight = None

    def context_hook(module, args, refined):
        features, mask, alpha = args
        b, c, h, w = features.shape
        assert (b, c, h, w) == (2, 16, 512, 512)
        assert mask.shape == alpha.shape == (2, 1, 512, 512)
        assert refined.shape == features.shape
        outside = (refined.detach() * (1 - mask)).abs().max().item()
        assert outside == 0.0
        assert not alpha.requires_grad and alpha.grad_fn is None
        report['context_calls'].append(dict(
            input_shape=list(features.shape), alpha_shape=list(alpha.shape),
            output_shape=list(refined.shape), outside_mask_abs_max=outside,
            training=module.training, grad_enabled=torch.is_grad_enabled(),
            refined_requires_grad=refined.requires_grad))

    def outer_hook(model, args, outs):
        x = args[0]
        assert outs['stage1_logits'].shape == outs['logits'].shape == (2, 20, 512, 512)
        assert outs['alpha_map'].shape == (2, 1, 512, 512)
        assert model.class_alpha.device == x.device
        torch.testing.assert_close(model.class_alpha.cpu(), torch.tensor(CLASS_ALPHA), rtol=0, atol=0)
        assert not outs['stage1_logits'].requires_grad and outs['stage1_logits'].grad_fn is None
        assert not outs['alpha_map'].requires_grad and outs['alpha_map'].grad_fn is None
        assert outs['logits'].requires_grad == (model.training and torch.is_grad_enabled())
        assert torch.isfinite(outs['stage1_logits']).all()
        assert torch.isfinite(outs['alpha_map']).all()
        assert outs['alpha_map'].min().item() >= 0.6 - 1e-6
        assert outs['alpha_map'].max().item() <= 1.6 + 1e-6
        report['forward_checks'].append(dict(
            alpha_mode=model.alpha_mode, input_shape=list(x.shape),
            stage1_shape=list(outs['stage1_logits'].shape), alpha_shape=list(outs['alpha_map'].shape),
            stage2_shape=list(outs['logits'].shape), stage1_requires_grad=False,
            alpha_requires_grad=False, stage2_requires_grad=outs['logits'].requires_grad,
            training=model.training, same_model_for_both_stages=True))

    def before_step(optimizer, args, kwargs):
        nonlocal before_weight
        conv = trainer.model.local_context.conv.conv.weight
        parameters = {'ringconv': conv, 'backbone': trainer.model.stem_feat.c3x3.conv.weight,
                      'final_head': trainer.model.final_logits.weight}
        norms = {}
        for name, param in parameters.items():
            assert param.grad is not None, f'{name}: missing gradient'
            assert torch.isfinite(param.grad).all(), f'{name}: nonfinite gradient'
            norms[name] = param.grad.norm().item()
            assert norms[name] > 0
        report['gradients'].append(norms)
        before_weight = conv.detach().cpu().clone()

    def after_step(optimizer, args, kwargs):
        assert not torch.equal(before_weight, trainer.model.local_context.conv.conv.weight.detach().cpu())
        report['gradients'][-1]['ringconv_updated'] = True

    try:
        report['validation_sample'] = check_sample(trainer.parser.valid_dataset)
        assert sum(p.numel() for p in trainer.model.parameters()) == 28873322
        report['parameters'] = 28873322
        assert 'local_context.context_scale' not in trainer.model.state_dict()
        assert 'class_alpha' in trainer.model.state_dict()
        assert all(id(trainer.model.class_alpha) != id(p)
                   for group in trainer.optimizer.param_groups for p in group['params'])
        for model in (trainer.model, trainer.ema_model):
            if model is not None:
                handles.append(model.local_context.register_forward_hook(context_hook))
                handles.append(model.register_forward_hook(outer_hook))
        with IterationTimer(trainer) as timer:
            handles.append(trainer.optimizer.register_step_pre_hook(before_step))
            handles.append(trainer.optimizer.register_step_post_hook(after_step))
            report['base_smoke'] = run_base_smoke(trainer, batches, train_only=False)
        report['timing'] = timer.summary()
        assert len(report['gradients']) == 3
        report['soft_validation_alpha'] = trainer.last_alpha_stats
        if trainer.ema_model is not None:
            torch.testing.assert_close(trainer.model.class_alpha, trainer.ema_model.class_alpha, rtol=0, atol=0)

        # Use real validation features; the labels never enter the model.
        batch = next(iter(trainer.parser.get_valid_set()))
        features, mask = batch[:2]
        x = torch.cat((features, mask), dim=1).to(trainer.device)
        eval_model = trainer.ema_model if trainer.use_ema else trainer.model
        original_mode = eval_model.alpha_mode
        eval_model.eval()
        report['additional_forward_modes'] = {}
        try:
            for mode in ('hard', 'global'):
                eval_model.alpha_mode = mode
                with torch.no_grad():
                    outs = eval_model(x)
                assert torch.isfinite(outs['logits']).all()
                stats = AlphaMapStats(mode)
                stats.update(outs['alpha_map'], x[:, 16:17], outs['stage1_logits'])
                report['additional_forward_modes'][mode] = stats.summary()
                del outs
        finally:
            eval_model.alpha_mode = original_mode
        report['status'] = 'passed'
        trainer.logger.info('H4 smoke passed: 3 optimizer steps, 1 validation batch, Hard/Global forward checks')
        return report
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for handle in handles:
            handle.remove()
        if trainer.gpu:
            report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
            report['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        trainer.logger.info(f'H4 smoke report: {report_path}')


def reference_main():
    parser = argparse.ArgumentParser(description='H4-only tooling: fresh bounded H2 timing reference')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--log', required=True)
    args = parser.parse_args()
    log = Path(args.log)
    log.mkdir(parents=True, exist_ok=False)
    from loguru import logger
    from trainer_PointNetOnly_Local3x3 import Trainer as H2Trainer
    arch = yaml.safe_load(Path('config/arch/sjnet_pointnet17_local3x3.yaml').read_text())
    data = yaml.safe_load(Path('config/labels/semantic-kitti.yaml').read_text())
    (log / 'arch_cfg.yaml').write_text(yaml.safe_dump(arch, sort_keys=False))
    (log / 'data_cfg.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    logger.add(str(log / 'log.txt'))
    trainer = H2Trainer(arch, data, args.dataset, str(log), logger, None, arch['model']['use_mps'], None)
    try:
        with IterationTimer(trainer) as timer:
            report = run_base_smoke(trainer, 3)
        report['timing'] = timer.summary()
        (log / 'h2_reference_report.json').write_text(json.dumps(report, indent=2) + '\n')
    finally:
        trainer.writer.close()


if __name__ == '__main__':
    reference_main()
