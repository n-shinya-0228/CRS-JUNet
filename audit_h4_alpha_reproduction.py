"""Compare the analysis path with the original frozen H4 validator on cached batches."""

import argparse
from itertools import islice
import json
from pathlib import Path
from unittest.mock import Mock

import torch

import analyze_h4_alpha as analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=analysis.OUTPUT_DIR / 'reproduction_audit')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.fastest = True
    model, arch, data, metadata = analysis.load_best_model(device=device)
    original_parser = analysis.Parser('SemanticKitti', data, arch, gt=True, shuffle_train=False)
    batches = list(islice(original_parser.get_valid_set(), 3))
    iterator = getattr(original_parser.get_valid_set(), '_iterator', None)
    if iterator is not None:
        iterator._shutdown_workers()
    context = analysis.build_loss_context(arch, data, device, 11)
    context.ema_model, context.use_ema = model, True
    context.multi_gpu, context.gpu, context.expected_in_channels = False, True, 17
    context.log, context._alpha_epoch = str(args.output), 11
    context.logger, context.writer = Mock(), Mock()
    initial_digest = analysis.model_digest(model)
    original_evaluator = analysis.iouEval(20, device, [0])
    original_accuracy, original_miou, original_loss = context.validate(
        batches, model, original_evaluator, original_parser.get_xentropy_class_string)
    evaluator = analysis.iouEval(20, device, [0])
    max_difference = dict(stage1=0.0, alpha=0.0, stage2=0.0)
    disagreement_cells, loss_sum, frames = 0, 0.0, 0
    for batch in batches:
        features, mask, labels = batch[:3]
        x = torch.cat((features, mask), dim=1).to(device)
        mask, labels, height = mask.to(device), labels.to(device), batch[8].to(device)
        with torch.no_grad():
            reference = model(x)
        with torch.inference_mode():
            first = analysis.shared_stage1(model, x)
            alpha = analysis.alpha_for_mode(model, first, 'soft')
            outputs = model._forward_stage(x, alpha)
            for key, actual, expected in (('stage1', first, reference['stage1_logits']),
                                          ('alpha', alpha, reference['alpha_map']),
                                          ('stage2', outputs['logits'], reference['logits'])):
                max_difference[key] = max(max_difference[key], (actual - expected).abs().max().item())
            disagreement_cells += (outputs['logits'].argmax(1) != reference['logits'].argmax(1)).sum().item()
            boundary = context._compute_boundary_gt(labels) * mask
            loss_sum += context._mix_losses(outputs, labels, boundary, mask, paste_mask=None).item() * x.shape[0]
            evaluator.addBatch(analysis.corrected_predictions(outputs['logits'], height), labels)
        frames += x.shape[0]
    miou, _ = evaluator.getIoU()
    audit = dict(frames=frames, checkpoint_sha256=metadata['checkpoint_sha256'],
                 selected_state_dict=metadata['selected_state_dict'],
                 original_validator=dict(miou=original_miou, accuracy=original_accuracy, loss=original_loss),
                 analysis_path=dict(miou=miou.item(), accuracy=evaluator.getacc().item(), loss=loss_sum / frames),
                 max_absolute_logit_or_alpha_difference=max_difference,
                 stage2_argmax_disagreement_cells=disagreement_cells,
                 weights_unchanged=initial_digest == analysis.model_digest(model),
                 precision='FP32', cudnn_deterministic=torch.backends.cudnn.deterministic,
                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 matmul_precision=torch.get_float32_matmul_precision())
    audit['passed'] = (audit['weights_unchanged'] and disagreement_cells == 0
                       and abs(original_miou - miou.item()) < 1e-12
                       and abs(original_accuracy - evaluator.getacc().item()) < 1e-12
                       and abs(original_loss - loss_sum / frames) < 1e-8)
    (args.output / 'reproduction_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)
    if not audit['passed']:
        raise RuntimeError('Original H4 validator and analysis path disagree')


if __name__ == '__main__':
    main()
