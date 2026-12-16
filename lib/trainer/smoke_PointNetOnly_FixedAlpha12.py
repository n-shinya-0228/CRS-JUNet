"""H5 assertions around the unchanged H2/H1 real-loop bounded smoke test."""

import json
import os

import torch

from smoke_PointNetOnly import check_sample, run_smoke_test as run_base_smoke


def run_smoke_test(trainer, batches, train_only=False):
    if batches != 3 or train_only:
        raise ValueError('H5 smoke requires 3 training batches and 1 real validation batch')
    if trainer.ARCH['train']['batch_size'] != 2:
        raise ValueError('H5 must preserve H2 batch_size=2')
    model = trainer.model
    assert type(model).__name__ == 'SJNet3_PointNetOnly_FixedAlpha12'
    context = model.local_context
    alpha = context.fixed_alpha
    optimizer_ids = {id(p) for group in trainer.optimizer.param_groups for p in group['params']}
    assert len(trainer.optimizer.param_groups) == 1
    assert id(alpha) not in optimizer_ids
    assert 'fixed_alpha' in dict(context.named_buffers())
    assert 'fixed_alpha' not in dict(context.named_parameters())
    assert sum(p.numel() for p in model.parameters()) == 28873322
    assert all(id(p) in optimizer_ids for p in context.parameters())
    report = dict(
        status='running', parameters=28873322, batch_size=2, alpha_in_optimizer=False,
        alpha_is_buffer=True, alpha_has_gradient=False, gradients=[], context_calls=[],
        forward_calls=[], optimizer_steps=0, full_training_started=False,
    )
    handles = []
    active = {}
    before_weights = {}
    weights = {
        'ringconv': context.conv.conv.weight,
        'junnet_stem': model.stem_feat.c3x3.conv.weight,
        'junnet_final': model.final_logits.weight,
    }

    def check_alpha(module):
        value = module.local_context.fixed_alpha
        assert value.shape == torch.Size([]) and value.dtype == torch.float32
        assert value.device == next(module.parameters()).device
        assert torch.equal(value, value.new_tensor(1.2))
        assert not value.requires_grad and value.grad is None

    def before_model(module, args):
        assert list(args[0].shape) == [2, 17, 512, 512]
        check_alpha(module)
        active[id(module)] = dict(
            phase='train' if module.training else 'valid', context=0, stem=0, head=0
        )

    def check_context(module, args, refined):
        features, mask = args
        assert list(features.shape) == [2, 16, 512, 512]
        assert list(mask.shape) == [2, 1, 512, 512]
        assert refined.shape == features.shape and torch.isfinite(refined).all()
        outside_max = (refined.detach() * (1 - mask)).abs().max().item()
        assert outside_max == 0.0
        report['context_calls'].append(dict(
            phase='train' if module.training else 'valid', input_shape=list(features.shape),
            mask_shape=list(mask.shape), output_shape=list(refined.shape),
            outside_mask_abs_max=outside_max, alpha=module.fixed_alpha.item(),
        ))

    def count_call(owner, name):
        def hook(module, args, output):
            active[id(owner)][name] += 1
        return hook

    def after_model(module, args, outputs):
        calls = active.pop(id(module))
        assert all(calls[name] == 1 for name in ('context', 'stem', 'head'))
        check_alpha(module)
        report['forward_calls'].append(calls)

    def before_step(optimizer, args, kwargs):
        check_alpha(model)
        record = {}
        for name, weight in weights.items():
            grad = weight.grad
            assert grad is not None and torch.isfinite(grad).all(), name
            norm = grad.detach().float().norm().item()
            assert norm > 0.0, name
            record[name] = dict(finite=True, norm=norm)
            before_weights[name] = weight.detach().cpu().clone()
        report['gradients'].append(record)
        trainer.logger.info(f'H5 gradients: {record}')

    def after_step(optimizer, args, kwargs):
        check_alpha(model)
        for name, weight in weights.items():
            assert not torch.equal(before_weights[name], weight.detach().cpu()), name
            report['gradients'][-1][name]['weight_updated'] = True
        report['optimizer_steps'] += 1

    try:
        check_alpha(model)
        report['validation_sample'] = check_sample(trainer.parser.valid_dataset)
        models = [model] + ([trainer.ema_model] if trainer.ema_model is not None else [])
        for instance in models:
            check_alpha(instance)
            handles.append(instance.register_forward_pre_hook(before_model))
            handles.append(instance.local_context.register_forward_hook(check_context))
            for name, submodule in (('context', instance.local_context),
                                    ('stem', instance.stem_feat), ('head', instance.final_logits)):
                handles.append(submodule.register_forward_hook(count_call(instance, name)))
            handles.append(instance.register_forward_hook(after_model))
        handles.append(trainer.optimizer.register_step_pre_hook(before_step))
        handles.append(trainer.optimizer.register_step_post_hook(after_step))
        base = run_base_smoke(trainer, batches, train_only=False)
        assert report['optimizer_steps'] == 3
        assert [item['phase'] for item in report['forward_calls']] == ['train'] * 3 + ['valid']
        for instance in models:
            check_alpha(instance)
        report.update(
            status='passed', alpha=alpha.item(), alpha_grad_is_none=alpha.grad is None,
            validation_metrics=trainer.last_validation_metrics,
            peak_allocated_gib=base['peak_allocated_bytes'] / 2**30,
            peak_reserved_gib=base['peak_reserved_bytes'] / 2**30,
        )
        return {**base, 'fixed_alpha': report}
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for handle in handles:
            handle.remove()
        path = os.path.join(trainer.log, 'fixedalpha12_smoke_report.json')
        with open(path, 'w') as stream:
            json.dump(report, stream, indent=2)
        trainer.logger.info(f'H5 fixed-alpha report: {path}')
