"""H2-specific assertions around the unchanged H1 bounded smoke test."""

import json
import os

import torch

from smoke_PointNetOnly import check_sample, run_smoke_test as run_h1_smoke_test


def run_smoke_test(trainer, batches, train_only=False):
    if trainer.ARCH['train']['batch_size'] != 2:
        raise ValueError("H2 must keep batch_size=2")
    model = trainer.model
    context = model.local_context
    weight = context.conv.conv.weight
    context_params = list(context.parameters())
    optimizer_ids = {id(p) for group in trainer.optimizer.param_groups for p in group['params']}
    assert all(id(p) in optimizer_ids for p in context_params)
    assert len(trainer.optimizer.param_groups) == 1
    added = sum(p.numel() for p in context_params)
    total = sum(p.numel() for p in model.parameters())
    assert added == 2336
    report = dict(
        status="running", h1_parameters=total - added, h2_parameters=total,
        added_parameters=added, batch_size=2, local_context_in_optimizer=True,
        gradient_parameter="local_context.conv.conv.weight", gradients=[],
        context_calls=[], full_training_started=False,
    )
    trainer.logger.info(f"H1 parameters: {total - added}; H2: {total}; added: {added}")
    handles = []
    before_step_weight = None

    def check_context(module, args, refined):
        features, mask = args
        b, c, h, w = features.shape
        assert c == 16 and mask.shape == (b, 1, h, w)
        assert refined.shape == features.shape
        with torch.no_grad():
            assert torch.isfinite(refined).all()
            outside_max = (refined * (1 - mask)).abs().max().item()
            assert outside_max == 0.0
        record = dict(
            phase="train" if module.training else "eval",
            input_shape=list(features.shape), mask_shape=list(mask.shape),
            output_shape=list(refined.shape), outside_mask_abs_max=outside_max,
        )
        report['context_calls'].append(record)
        trainer.logger.info(f"Local Context: {record}")

    def check_gradient(optimizer, args, kwargs):
        nonlocal before_step_weight
        grad = weight.grad
        assert grad is not None, "Local Context conv gradient is None"
        assert torch.isfinite(grad).all(), "Nonfinite Local Context gradient"
        norm = grad.detach().float().norm().item()
        assert norm > 0.0, "Local Context gradient norm is zero"
        report['gradients'].append(dict(norm=norm, finite=True, is_none=False))
        before_step_weight = weight.detach().cpu().clone()
        trainer.logger.info(f"Local Context conv gradient: finite, norm={norm:.8f}")

    def check_update(optimizer, args, kwargs):
        assert not torch.equal(before_step_weight, weight.detach().cpu())
        report['gradients'][-1]['weight_updated'] = True

    try:
        if not train_only:
            report['validation_sample'] = check_sample(trainer.parser.valid_dataset)
            trainer.logger.info(f"Validation dataset sanity: {report['validation_sample']}")
        handles.append(context.register_forward_hook(check_context))
        if trainer.ema_model is not None:
            handles.append(trainer.ema_model.local_context.register_forward_hook(check_context))
        handles.append(trainer.optimizer.register_step_pre_hook(check_gradient))
        handles.append(trainer.optimizer.register_step_post_hook(check_update))
        base_report = run_h1_smoke_test(trainer, batches, train_only=train_only)
        assert len(report['gradients']) == base_report['optimizer_steps']
        assert all(item['weight_updated'] for item in report['gradients'])
        report['status'] = 'passed'
        report['peak_allocated_bytes'] = base_report['peak_allocated_bytes']
        report['peak_reserved_bytes'] = base_report['peak_reserved_bytes']
        return {**base_report, 'local_context': report}
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for handle in handles:
            handle.remove()
        path = os.path.join(trainer.log, 'local_context_report.json')
        with open(path, 'w') as stream:
            json.dump(report, stream, indent=2)
        trainer.logger.info(f"Local Context report: {path}")
