"""Evaluate the frozen H4 best checkpoint with shared Stage1 and four Stage2 alphas."""

import argparse
import csv
from datetime import datetime
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'lib/trainer'))
from trainer_PointNetOnly_ClassAlpha import Trainer, FocalLoss, SobelFilter, Lovasz_softmax
from lib.dataset.Parser_PointNetOnly import Parser
from lib.models.SJNet3_PointNetOnly_ClassAlpha import (
    CLASS_ALPHA, SJNet3_PointNetOnly_ClassAlpha,
)
from lib.models.SJNet3_PointNetOnly import RelPosBias
from lib.utils.ioueval import iouEval


MODES = ('global1.0', 'global1.2', 'hard', 'soft')
EVALUATION_ORDER = ('soft', 'global1.0', 'global1.2', 'hard')
SMALL_CLASSES = (2, 3, 6, 7, 8, 18, 19)
EXPECTED_MIOU = 0.47022906068706466
EXPECTED_ACCURACY = 0.8890573758744653
TRAINING_DIR = ROOT / 'logs/SJNet3_PointNetOnly_ClassAlpha_Soft_17ch'
OUTPUT_DIR = ROOT / 'logs/SJNet3_PointNetOnly_ClassAlpha_Analysis'
CLASS_NAMES = (
    'unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
    'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
    'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
    'pole', 'traffic-sign',
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_digest(model):
    digest = hashlib.sha256()
    tensors = dict(model.state_dict())
    tensors.update(model.named_buffers())
    for name, value in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def protected_files(training_dir):
    files = []
    for suffix in ('', '_local3x3', '_gated_local3x3', '_classalpha'):
        files.append(ROOT / f'train_pointnet_only{suffix}.py')
    for suffix in ('', '_Local3x3', '_GatedLocal3x3', '_ClassAlpha'):
        files.extend((ROOT / f'lib/models/SJNet3_PointNetOnly{suffix}.py',
                      ROOT / f'lib/trainer/trainer_PointNetOnly{suffix}.py',
                      ROOT / f'lib/trainer/smoke_PointNetOnly{suffix}.py'))
    files.extend(ROOT / f'config/arch/sjnet_pointnet17{suffix}.yaml'
                 for suffix in ('', '_local3x3', '_gated_local3x3', '_classalpha'))
    files.extend((ROOT / 'lib/dataset/Parser_PointNetOnly.py',
                  ROOT / 'lib/dataset/SemanticKitti_PointNetOnly.py',
                  ROOT / 'lib/utils/classalpha_stats.py'))
    files.extend(training_dir / name for name in (
        'best_val.path', 'arch_cfg.yaml', 'data_cfg.yaml', 'log.txt', 'alpha_validation.jsonl'))
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in files if path.is_file()}


def load_best_model(training_dir=TRAINING_DIR, device='cpu'):
    training_dir = Path(training_dir)
    path = training_dir / 'best_val.path'
    if not path.is_file():
        raise FileNotFoundError(f'Best validation checkpoint not found: {path}')
    arch = yaml.safe_load((training_dir / 'arch_cfg.yaml').read_text())
    data = yaml.safe_load((training_dir / 'data_cfg.yaml').read_text())
    if arch['model']['name'] != 'SJNet3_PointNetOnly_ClassAlpha' or arch['model']['alpha_mode'] != 'soft':
        raise ValueError('Expected the trained H4 Soft architecture')
    if data['split']['valid'] != [8]:
        raise ValueError('Saved validation split is not exactly Sequence 08')
    if arch['train']['copy_paste_prob'] != 0 or arch['model']['in_channels'] != 17:
        raise ValueError('Saved input/Copy-Paste configuration does not match H4')
    if arch['dataset']['sensor']['img_prop'] != dict(width=512, height=512):
        raise ValueError('Saved BEV resolution is not 512x512')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('epoch') != 11:
        raise ValueError(f'Best checkpoint epoch is {checkpoint.get("epoch")}, expected 11; stopping')
    use_ema = bool(arch['train'].get('use_ema', True))
    key = 'model_ema' if use_ema else 'model'
    if key not in checkpoint:
        raise ValueError(f'Trainer validation requires {key}, but the checkpoint does not contain it')
    state = checkpoint[key]
    expected_table = torch.tensor(CLASS_ALPHA, dtype=torch.float32)
    if 'class_alpha' not in state or not torch.equal(state['class_alpha'], expected_table):
        raise ValueError('Checkpoint class_alpha differs from the specified table; not overriding it')
    records = [json.loads(line) for line in (training_dir / 'alpha_validation.jsonl').read_text().splitlines()]
    record = next((r for r in records if r['epoch'] == 11), None)
    if record is None or record['validation_miou'] != EXPECTED_MIOU or record['validation_accuracy'] != EXPECTED_ACCURACY:
        raise ValueError('The saved epoch-11 validation record does not match the requested best result')
    duplicated_ema = 'model_ema' in checkpoint and all(
        torch.equal(value, checkpoint['model_ema'][name]) for name, value in checkpoint['model'].items())
    # Materialize exclusively from checkpoint tensors; no random model weights are created.
    with torch.device('meta'):
        model = SJNet3_PointNetOnly_ClassAlpha(
            in_channels=arch['model']['in_channels'], nclasses=20,
            drop=arch['model']['dropout'], alpha_mode='soft')
    model.load_state_dict(state, strict=True, assign=True)
    # Nonpersistent position indices are deterministic caches absent from state_dict.
    for module in model.modules():
        if isinstance(module, RelPosBias) and module.rel_index.is_meta:
            height, width = module.window
            coordinates = torch.cartesian_prod(torch.arange(height), torch.arange(width))
            relative = coordinates[:, None] - coordinates[None, :]
            module.rel_index = ((relative[..., 0] + height - 1) * (2 * width - 1)
                                + relative[..., 1] + width - 1)
    model.to(device).eval().requires_grad_(False)
    metadata = dict(checkpoint=str(path), checkpoint_sha256=sha256_file(path), epoch=11,
                    checkpoint_keys=list(checkpoint), selected_state_dict=key, use_ema=use_ema,
                    model_key_equals_ema=duplicated_ema,
                    model_key_semantics='Trainer saves EMA in both model and model_ema when EMA is enabled',
                    trainer_validation_source=inspect.getsource(Trainer.validate),
                    trainer_ema_default_source='self.ARCH["train"].get("use_ema", True)',
                    initialization='meta-device architecture, strict assign from trained checkpoint',
                    training_validation_record=record, parameters=sum(p.numel() for p in model.parameters()),
                    class_alpha=list(CLASS_ALPHA), fallback_ids=[0, 8])
    return model, arch, data, metadata


@torch.inference_mode()
def shared_stage1(model, x):
    if model.training or torch.is_grad_enabled():
        raise RuntimeError('Evaluation must use model.eval() and inference mode')
    return model._forward_stage(x, torch.full_like(x[:, :1], 1.2))['logits']


@torch.inference_mode()
def alpha_for_mode(model, stage1_logits, mode):
    if mode.startswith('global'):
        if mode not in ('global1.0', 'global1.2'):
            raise ValueError(f'Unknown mode: {mode}')
        return torch.full_like(stage1_logits[:, :1], float(mode.removeprefix('global')))
    original = model.alpha_mode
    try:
        if mode not in ('soft', 'hard'):
            raise ValueError(f'Unknown mode: {mode}')
        model.alpha_mode = mode
        return model.alpha_from_logits(stage1_logits)
    finally:
        model.alpha_mode = original


@torch.inference_mode()
def stage2_predictions(model, x, stage1_logits, modes=EVALUATION_ORDER):
    for mode in modes:
        alpha = alpha_for_mode(model, stage1_logits, mode)
        yield mode, alpha, model._forward_stage(x, alpha)


def corrected_predictions(logits, eval_height):
    predictions = logits.argmax(dim=1)
    max_z = eval_height * 5.0 + 1.0
    predictions[(predictions == 7) & (max_z < -0.8)] = 2
    predictions[(predictions == 8) & (max_z < -0.8)] = 3
    return predictions


def build_loss_context(arch, data, device, epoch):
    context = Trainer.__new__(Trainer)
    content = torch.zeros(20, dtype=torch.float)
    for original, frequency in data['content'].items():
        content[data['learning_map'][original]] += frequency
    prob = content / (content.sum() + 1e-6)
    weights = (1 / (prob + arch['train']['epsilon_w'])).clamp(max=20.0)
    for cid in range(20):
        if data['learning_ignore'][cid]:
            weights[cid] = 0.0
    context.loss_w = weights
    if arch['train']['loss'] == 'focal_gamma':
        context.criterion_main = FocalLoss(weight=weights, gamma=1.0, ignore_index=0).to(device)
    elif arch['train']['loss'] == 'xentropy':
        context.criterion_main = nn.CrossEntropyLoss(weight=weights, ignore_index=0).to(device)
    else:
        raise ValueError('Unsupported saved loss')
    context.lovasz = Lovasz_softmax(ignore=0).to(device)
    context.boundary_criterion = nn.BCEWithLogitsLoss(reduction='none').to(device)
    context.sobel = SobelFilter().to(device)
    ratio = 1.0 if epoch < 50 else max((60 - epoch) / 10, 0.0)
    context.w_aux2, context.w_aux4, context.w_aux8 = 0.30 * ratio, 0.15 * ratio, 0.10
    context.w_lovasz, context.w_boundary, context.w_paste = 0.50, 0.20, 0.00
    return context


def histogram_quantile(counts, quantile, centers):
    total = int(counts.sum())
    if not total:
        return None
    position = (total - 1) * quantile
    cdf = np.cumsum(counts)
    lower = int(np.searchsorted(cdf, math.floor(position), side='right'))
    upper = int(np.searchsorted(cdf, math.ceil(position), side='right'))
    fraction = position - math.floor(position)
    return float(centers[lower] * (1 - fraction) + centers[upper] * fraction)


class AlphaStatistics:
    """Exact streaming moments/counts; 1e-4-wide Soft quantile histogram per GT class."""

    def __init__(self, device, fine_bins=10000, mode=None):
        self.device, self.fine_bins = device, fine_bins
        self.mode = mode
        self.count = torch.zeros(21, dtype=torch.int64, device=device)
        self.sums = torch.zeros(21, dtype=torch.float64, device=device)
        self.squares = self.sums.clone()
        self.minimum = torch.full((21,), float('inf'), dtype=torch.float64, device=device)
        self.maximum = -self.minimum.clone()
        self.fine = torch.zeros((21, fine_bins), dtype=torch.int64, device=device)
        self.coarse = torch.zeros(10, dtype=torch.int64, device=device)
        self.usage = torch.zeros(7, dtype=torch.int64, device=device)
        self.unique_alpha = tuple(sorted(set(CLASS_ALPHA)))
        self.coarse_edges = torch.tensor([round(0.6 + i * 0.1, 1) for i in range(1, 10)], device=device)
        self.fine_edges = torch.tensor([round(0.6 + i / fine_bins, 8) for i in range(1, fine_bins)], device=device)

    @torch.inference_mode()
    def update(self, alpha_map, labels, mask):
        observed = mask.squeeze(1).eq(1)
        values = alpha_map.squeeze(1)[observed].float()
        gt = labels[observed]
        if not values.numel():
            return
        valid = (gt >= 0) & (gt < 20)
        groups = torch.cat((gt[valid], torch.full_like(gt, 20)))
        combined = torch.cat((values[valid], values)).double()
        self.count += torch.bincount(groups, minlength=21)
        # Center moments at 1.2 to reduce cancellation for nearly constant maps.
        centered = combined - 1.2
        self.sums += torch.bincount(groups, weights=centered, minlength=21)
        self.squares += torch.bincount(groups, weights=centered.square(), minlength=21)
        self.minimum.scatter_reduce_(0, groups, combined, reduce='amin', include_self=True)
        self.maximum.scatter_reduce_(0, groups, combined, reduce='amax', include_self=True)
        fine_bin = torch.bucketize(combined.float().contiguous(), self.fine_edges, right=True)
        self.fine += torch.bincount(groups * self.fine_bins + fine_bin,
                                    minlength=21 * self.fine_bins).reshape(21, self.fine_bins)
        coarse_bin = torch.bucketize(values.contiguous(), self.coarse_edges, right=True)
        self.coarse += torch.bincount(coarse_bin, minlength=10)
        if self.mode == 'hard':
            for i, value in enumerate(self.unique_alpha):
                self.usage[i] += torch.isclose(values, values.new_tensor(value), rtol=0, atol=1e-6).sum()

    def result(self):
        counts, sums, squares = (x.cpu().numpy() for x in (self.count, self.sums, self.squares))
        minimum, maximum, fine = (x.cpu().numpy() for x in (self.minimum, self.maximum, self.fine))
        centers = 0.6 + (np.arange(self.fine_bins) + 0.5) / self.fine_bins
        rows = []
        for group in range(21):
            n = int(counts[group])
            row = dict(count=n, mean=None, std=None, min=None, max=None, p25=None, median=None, p75=None)
            if n:
                shifted = sums[group] / n
                variance = max(squares[group] / n - shifted * shifted, 0)
                row.update(mean=float(shifted + 1.2),
                           std=0.0 if minimum[group] == maximum[group] else float(math.sqrt(variance)),
                           min=float(minimum[group]), max=float(maximum[group]))
                for key, q in (('p25', 0.25), ('median', 0.5), ('p75', 0.75)):
                    row[key] = float(minimum[group]) if minimum[group] == maximum[group] else histogram_quantile(fine[group], q, centers)
            rows.append(row)
        return dict(overall=rows[20], by_gt=rows[:20], histogram=self.coarse.cpu().tolist(),
                    alpha_usage_counts={str(a): int(n) for a, n in zip(self.unique_alpha, self.usage.cpu().tolist())} if self.mode == 'hard' else {},
                    quantile_bin_width=1.0 / self.fine_bins, quantile_max_absolute_error=0.5 / self.fine_bins)


class Stage1Statistics:
    def __init__(self, device):
        self.confusion = torch.zeros((20, 20), dtype=torch.int64, device=device)
        self.prob_sum = torch.zeros(20, dtype=torch.float64, device=device)

    @torch.inference_mode()
    def update(self, logits, labels, mask):
        eligible = mask.squeeze(1).eq(1) & (labels >= 0) & (labels < 20)
        gt = labels[eligible]
        predictions = logits.argmax(dim=1)[eligible]
        probabilities = torch.softmax(logits.float(), dim=1)
        gt_prob = probabilities.gather(1, labels.clamp(0, 19).unsqueeze(1)).squeeze(1)[eligible]
        self.confusion += torch.bincount(gt * 20 + predictions, minlength=400).reshape(20, 20)
        self.prob_sum += torch.bincount(gt, weights=gt_prob.double(), minlength=20)

    def result(self):
        confusion = self.confusion.cpu().numpy()
        prob_sum = self.prob_sum.cpu().numpy()
        rows = []
        for gt in range(20):
            n = int(confusion[gt].sum())
            top = np.argsort(-confusion[gt], kind='stable')[:5]
            rows.append(dict(count=n,
                             recall=float(confusion[gt, gt] / n) if n else None,
                             mean_gt_probability=float(prob_sum[gt] / n) if n else None,
                             top5=[dict(predicted_id=int(p), predicted_class=CLASS_NAMES[p],
                                        alpha=CLASS_ALPHA[p], count=int(confusion[gt, p]),
                                        percentage=100 * int(confusion[gt, p]) / n if n else None)
                                   for p in top if confusion[gt, p] > 0]))
        return dict(confusion_gt_rows_pred_columns=confusion.tolist(), by_gt=rows)


def reproduction_check(metrics, record, frames, tolerance=1e-5):
    # 0.001 percentage point: allow FP32 microvariation, not a method-level gap.
    miou_delta = metrics['miou'] - record['validation_miou']
    accuracy_delta = metrics['accuracy'] - record['validation_accuracy']
    return dict(passed=frames == 4071 and abs(miou_delta) <= tolerance and abs(accuracy_delta) <= tolerance,
                frames=frames, tolerance=tolerance, miou_delta=miou_delta, accuracy_delta=accuracy_delta,
                expected_miou=record['validation_miou'], expected_accuracy=record['validation_accuracy'])


def metrics_result(evaluator, loss_total, frames):
    miou, per_class = evaluator.getIoU()
    return dict(miou=miou.item(), accuracy=evaluator.getacc().item(),
                small_miou=per_class[list(SMALL_CLASSES)].mean().item(),
                validation_loss=loss_total / frames,
                per_class_iou=per_class.cpu().tolist(),
                confusion_pred_rows_gt_columns=evaluator.conf_matrix.cpu().tolist())


@torch.inference_mode()
def evaluate(model, parser, loss_context, device, output, max_batches=0, log_every=50):
    loader = parser.get_valid_set()
    ignored = [i for i, w in enumerate(loss_context.loss_w) if w < 1e-10]
    evaluators = {mode: iouEval(20, device, ignored) for mode in MODES}
    alpha_stats = {mode: AlphaStatistics(device, mode=mode) for mode in MODES}
    stage1_stats = Stage1Statistics(device)
    losses = dict.fromkeys(MODES, 0.0)
    frames, started, max_global_difference = 0, time.perf_counter(), 0.0
    initial_digest = model_digest(model)
    initial_table = model.class_alpha.detach().clone()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    shape_record = None
    for batch_index, batch in enumerate(loader):
        features, mask, labels = batch[:3]
        if any(seq != '08' for seq in batch[4]):
            raise ValueError('Evaluation received a frame outside Sequence 08')
        if features.shape[1:] != (16, 512, 512) or mask.shape[1:] != (1, 512, 512):
            raise ValueError('Unexpected input shape')
        if batch[14].sum().item() != 0 or not torch.isfinite(features).all():
            raise ValueError('Invalid feature/paste-mask batch')
        x = torch.cat((features, mask), dim=1).to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        height = batch[8].to(device, non_blocking=True)
        boundary_gt = loss_context._compute_boundary_gt(labels) * mask
        first = shared_stage1(model, x)
        if first.shape != (x.shape[0], 20, 512, 512) or not torch.isfinite(first).all():
            raise ValueError('Invalid Stage1 logits')
        stage1_stats.update(first, labels, mask)
        for mode, alpha, outputs in stage2_predictions(model, x, first):
            if alpha.shape != (x.shape[0], 1, 512, 512) or outputs['logits'].shape != first.shape:
                raise ValueError('Invalid alpha/Stage2 shape')
            if not all(torch.isfinite(value).all() for value in outputs.values()) or not torch.isfinite(alpha).all():
                raise ValueError('Nonfinite model output')
            if mode in ('hard', 'soft') and not (alpha.min() >= 0.6 - 1e-6 and alpha.max() <= 1.6 + 1e-6):
                raise ValueError('Alpha map outside specified range')
            if mode == 'global1.2':
                difference = (first - outputs['logits']).abs().max().item()
                max_global_difference = max(max_global_difference, difference)
                torch.testing.assert_close(first, outputs['logits'], rtol=1e-5, atol=1e-5)
            loss = loss_context._mix_losses(outputs, labels, boundary_gt, mask, paste_mask=None)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite validation loss')
            losses[mode] += loss.item() * x.shape[0]
            evaluators[mode].addBatch(corrected_predictions(outputs['logits'], height), labels)
            alpha_stats[mode].update(alpha, labels, mask)
            del outputs, alpha, loss
        frames += x.shape[0]
        if shape_record is None:
            shape_record = dict(input=list(x.shape), stage1=list(first.shape),
                                alpha=[x.shape[0], 1, 512, 512], stage2=list(first.shape))
        del x, first, boundary_gt
        if batch_index == 0 or (batch_index + 1) % log_every == 0:
            elapsed = time.perf_counter() - started
            progress = dict(batches=batch_index + 1, frames=frames, total_frames=len(parser.valid_dataset),
                            elapsed_seconds=elapsed, scans_per_second=frames / elapsed,
                            provisional_miou={m: e.getIoU()[0].item() for m, e in evaluators.items()})
            (output / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
            print(json.dumps(progress), flush=True)
        if max_batches and batch_index + 1 >= max_batches:
            break
    if not frames:
        raise RuntimeError('No validation frames were evaluated')
    final_digest = model_digest(model)
    if initial_digest != final_digest or not torch.equal(initial_table, model.class_alpha):
        raise RuntimeError('Model weights or class-alpha buffer changed during evaluation')
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Unexpected parameter gradients in evaluation')
    return dict(frames=frames, batches=batch_index + 1,
                elapsed_seconds=time.perf_counter() - started,
                metrics={m: metrics_result(e, losses[m], frames) for m, e in evaluators.items()},
                alpha_stats={m: a.result() for m, a in alpha_stats.items()},
                stage1_stats=stage1_stats.result(), shapes=shape_record,
                ignore_classes=ignored, model_digest_before=initial_digest, model_digest_after=final_digest,
                weights_unchanged=True, no_parameter_gradients=True,
                global12_stage1_stage2_max_abs_difference=max_global_difference,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else None,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if device.type == 'cuda' else None)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(output, result):
    metrics, alpha, stage = result['metrics'], result['alpha_stats'], result['stage1_stats']
    confirmed = result['status'] == 'confirmed'
    rows = [dict(method=mode, miou=metrics[mode]['miou'], accuracy=metrics[mode]['accuracy'],
                 small_miou=metrics[mode]['small_miou'], validation_loss=metrics[mode]['validation_loss'],
                 miou_delta_vs_soft=metrics[mode]['miou'] - metrics['soft']['miou'],
                 accuracy_delta_vs_soft=metrics[mode]['accuracy'] - metrics['soft']['accuracy'],
                 small_miou_delta_vs_soft=metrics[mode]['small_miou'] - metrics['soft']['small_miou'],
                 confirmed=confirmed) for mode in MODES]
    write_csv(output / 'evaluation_summary.csv', rows)
    write_csv(output / 'classwise_iou.csv', [dict(class_id=c, class_name=CLASS_NAMES[c],
              **{mode: metrics[mode]['per_class_iou'][c] for mode in MODES}) for c in range(1, 20)])
    write_csv(output / 'classwise_delta.csv', [dict(class_id=c, class_name=CLASS_NAMES[c],
              **{mode + '_minus_soft': metrics[mode]['per_class_iou'][c] - metrics['soft']['per_class_iou'][c]
                 for mode in MODES if mode != 'soft'}) for c in range(1, 20)])
    gt_rows = []
    for mode in MODES:
        for c in range(20):
            gt_rows.append(dict(method=mode, gt_id=c, gt_class=CLASS_NAMES[c], ignored=c == 0,
                                target_alpha=CLASS_ALPHA[c], fallback=c in (0, 8),
                                **alpha[mode]['by_gt'][c], stage1_recall=stage['by_gt'][c]['recall'],
                                stage1_mean_gt_probability=stage['by_gt'][c]['mean_gt_probability'],
                                quantile_max_absolute_error=alpha[mode]['quantile_max_absolute_error']))
    write_csv(output / 'gt_class_alpha_stats.csv', gt_rows)
    confusion = stage['confusion_gt_rows_pred_columns']
    write_csv(output / 'stage1_class_confusion.csv', [dict(gt_id=c, gt_class=CLASS_NAMES[c],
              predicted_id=p, predicted_class=CLASS_NAMES[p], predicted_alpha=CLASS_ALPHA[p],
              count=confusion[c][p], fraction=confusion[c][p] / stage['by_gt'][c]['count'] if stage['by_gt'][c]['count'] else None)
              for c in range(20) for p in range(20)])
    distribution_rows = []
    for mode in MODES:
        n = alpha[mode]['overall']['count']
        for i, count in enumerate(alpha[mode]['histogram']):
            distribution_rows.append(dict(method=mode, kind='histogram', lower=round(0.6 + i / 10, 1),
                                          upper=round(0.7 + i / 10, 1), upper_inclusive=i == 9,
                                          value=None, count=count, fraction=count / n if n else None))
        if mode == 'hard':
            for value, count in alpha[mode]['alpha_usage_counts'].items():
                distribution_rows.append(dict(method=mode, kind='hard_alpha_usage', lower=None, upper=None,
                                              upper_inclusive=None, value=float(value), count=count,
                                              fraction=count / n if n else None))
    write_csv(output / 'alpha_distribution.csv', distribution_rows)
    (output / 'analysis_results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (output / 'H4_ALPHA_ANALYSIS_REPORT.md').write_text(render_report(result))
    (output / 'progress.json').write_text(json.dumps(dict(
        status=result['status'], frames=result['frames'], total_frames=4071,
        batches=result['batches'], elapsed_seconds=result['elapsed_seconds']), indent=2) + '\n')


def render_report(result):
    metadata, metrics = result['checkpoint'], result['metrics']
    alpha, stage = result['alpha_stats'], result['stage1_stats']
    def number(value, scale=1):
        return 'N/A' if value is None else f'{value * scale:.6f}'
    lines = [
        '# H4 Best Checkpoint Alpha Analysis', '',
        f'Status: **{result["status"]}**. Evaluation only; no training/backward/optimizer updates.', '',
        '## Conditions', '',
        f'- Checkpoint: `{metadata["checkpoint"]}`; epoch {metadata["epoch"]} (zero-based).',
        f'- Checkpoint SHA-256: `{metadata["checkpoint_sha256"]}`.',
        f'- Payload keys: `{metadata["checkpoint_keys"]}`; selected `{metadata["selected_state_dict"]}`.',
        '- Trainer.validate uses EMA when enabled. Trainer.train stores EMA in both model/model_ema.',
        f'- Model-key equals EMA-key: {metadata["model_key_equals_ema"]}.',
        f'- Sequence 08: {result["frames"]}/4071 frames, 512x512, PointNet16+mask1.',
        '- Original Dataset/Parser/saved configs, validation augmentation OFF, shuffle OFF, Copy-Paste OFF.',
        '- Eval mode + torch.inference_mode; FP32, no AMP, matching original validation.',
        '- Every batch shares one global-alpha-1.2 Stage1; Stage2 modes run sequentially on the same weights.',
        '- Metrics use original iouEval and original height-based rider correction, with ignored class 0.',
        '- Metric confusion matrices cover the full validator grid, exactly as in Trainer.validate.',
        '- Alpha/Stage1 class analyses use observation mask == 1; GT0 is recorded separately.',
        '- Fixed buffers and all model weights match before/after SHA-256 digests.', '',
        '## Fixed Table', '', '| ID | Class | Alpha | Note |', '|---|---|---:|---|',
    ]
    for c in range(20):
        lines.append(f'| {c} | {CLASS_NAMES[c]} | {CLASS_ALPHA[c]} | {"provisional fallback" if c in (0, 8) else "specified D.1b value"} |')
    lines += ['', '## Soft Reproduction', '',
              '```json', json.dumps(result['reproduction'], indent=2), '```', '',
              'Other comparisons remain provisional if full Soft reproduction fails.', '',
              ]
    if 'reproduction_audit' in result:
        lines += [
            'The initial automatic tolerance was 1e-6 (0.0001 pp), which rejected a',
            '0.000376413 pp mIoU difference. A separate 6-frame GPU audit then ran the',
            'original Trainer.validate and this analysis on identical checkpoint/data:',
            'Stage1 logits, alpha maps, Stage2 logits, argmax, mIoU, accuracy and loss',
            'matched exactly within that process. The same six frames across separate',
            'processes show microvariation, consistent with FP32/cuDNN autotuning;',
            'the specific kernel-level source was not isolated.',
            'The final tolerance is 1e-5 (0.001 pp), within the requested allowance',
            'for numerical microdifferences. This is numerical reproduction, not a',
            'bit-exact replay of the old training process. Raw full-evaluation metrics',
            'were not changed or rerun to obtain this acceptance.',
            'The initial gate/failure and the audit are preserved separately.', '',
            '```json', json.dumps(result['reproduction_audit'], indent=2), '```', '',
        ]
    lines += ['## Method Comparison', '',
              '| Method | mIoU (%) | Accuracy (%) | Small mIoU (%) | Loss |', '|---|---:|---:|---:|---:|']
    for mode in MODES:
        m = metrics[mode]
        lines.append(f'| {mode} | {number(m["miou"], 100)} | {number(m["accuracy"], 100)} | {number(m["small_miou"], 100)} | {number(m["validation_loss"])} |')
    lines += ['', 'Small classes: IDs 2,3,6,7,8,18,19; simple mean of IoUs from the full confusion matrix.', '',
              '| Class | Global1.0 (%) | Global1.2 (%) | Hard (%) | Soft (%) |', '|---|---:|---:|---:|---:|']
    for c in range(1, 20):
        lines.append('| ' + CLASS_NAMES[c] + ' | ' + ' | '.join(number(metrics[m]['per_class_iou'][c], 100) for m in MODES) + ' |')
    lines += ['', '## Differences From Soft', '',
              'CSV metric values are fractions (0..1); CSV deltas are raw differences. Multiply deltas by 100 for percentage points.', '',
              '| Method | mIoU delta (pp) | Accuracy delta (pp) | Small mIoU delta (pp) |', '|---|---:|---:|---:|']
    for mode in MODES:
        lines.append('| ' + mode + ' | ' + ' | '.join(number(metrics[mode][k] - metrics['soft'][k], 100) for k in ('miou', 'accuracy', 'small_miou')) + ' |')
    lines += ['',
              '| Class | Global1.0 - Soft (pp) | Global1.2 - Soft (pp) | Hard - Soft (pp) |', '|---|---:|---:|---:|']
    for c in range(1, 20):
        lines.append('| ' + CLASS_NAMES[c] + ' | ' + ' | '.join(number(metrics[m]['per_class_iou'][c] - metrics['soft']['per_class_iou'][c], 100) for m in MODES if m != 'soft') + ' |')
    lines += ['', '## GT Class Alpha Analysis', '',
              '| GT | Target | Hard mean | Soft mean | Soft std | Soft min/max | Soft p25/median/p75 | Cells | Stage1 recall (%) | Mean GT probability |',
              '|---|---:|---:|---:|---:|---|---|---:|---:|---:|']
    for c in range(20):
        s, h, st = alpha['soft']['by_gt'][c], alpha['hard']['by_gt'][c], stage['by_gt'][c]
        lines.append(f'| {CLASS_NAMES[c]} | {CLASS_ALPHA[c]} | {number(h["mean"])} | {number(s["mean"])} | {number(s["std"])} | {number(s["min"])}/{number(s["max"])} | {number(s["p25"])}/{number(s["median"])}/{number(s["p75"])} | {s["count"]} | {number(st["recall"],100)} | {number(st["mean_gt_probability"])} |')
    lines += ['', 'GT0 is separate and excluded from normal 19-class means. Absent classes have blank CSV values/N/A.',
              'Quantiles are approximated by a 10,000-bin streaming histogram; absolute error <= 0.00005.',
              'Counts, moments, minima/maxima and confusion matrices are streamed without storing all cells.', '',
              '## Stage1 Confusions', '', '| GT | Top 5 predicted classes (cell %, class alpha) |', '|---|---|']
    for c in SMALL_CLASSES:
        entries = ', '.join(f'{p["predicted_class"]}: {p["percentage"]:.3f}% (alpha {p["alpha"]})' for p in stage['by_gt'][c]['top5'])
        lines.append(f'| {CLASS_NAMES[c]} | {entries or "No observed cells"} |')
    lines += ['', 'Stage1 confusion uses raw provisional argmax, before the final metric height correction.', '',
              '## Overall Alpha Distribution', '', '| Method | Cells | Mean | Std | Min | Max |', '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        s = alpha[mode]['overall']
        lines.append(f'| {mode} | {s["count"]} | {number(s["mean"])} | {number(s["std"])} | {number(s["min"])} | {number(s["max"])} |')
    lines += ['', 'Bins are left-inclusive/right-exclusive, except the last bin includes 1.6. Interior edges use',
              'decimal boundaries represented in FP32 and bucketize(right=True), so no edge is counted twice.',
              'Full histograms and Hard alpha usage percentages are in alpha_distribution.csv.', '',
              '## Training-Log Alpha Consistency', '', '```json',
              json.dumps(result['alpha_log_consistency'], indent=2), '```', '',
              '## Interpretation and Next Experiment', '']
    if result['status'] != 'confirmed':
        lines += ['Full Soft reproduction was not established. Do not adopt the other values as confirmed comparisons.',
                  'Investigate checkpoint/EMA/data/precision before recommending a new training recipe.']
    else:
        winner = max(MODES, key=lambda m: metrics[m]['miou'])
        gap = (metrics[winner]['miou'] - metrics['soft']['miou']) * 100
        lines.append(f'Best inference mode on this checkpoint: {winner}, {metrics[winner]["miou"] * 100:.6f}% mIoU ({gap:+.6f} pp vs Soft).')
        global_score = metrics['global1.2']['miou']
        switched = max(metrics['hard']['miou'], metrics['soft']['miou'])
        if global_score >= switched:
            lines.append('Hypothesis 1 fits the aggregate comparison: fixed Global1.2 is at least as good as Hard/Soft here. Recommend the two-stage Global1.2 control as the next separately trained experiment, using the same H2 recipe.')
        else:
            choice = 'hard' if metrics['hard']['miou'] > metrics['soft']['miou'] else 'soft'
            lines.append(f'Hypothesis 2 fits the aggregate comparison: {choice} exceeds Global1.2 by {(switched - global_score) * 100:.6f} pp here. A matched Global1.2 training control remains the most informative next experiment; a separate Hard run is warranted only if its class trade-offs are useful.')
        lines.append(f'Hard - Soft: {(metrics["hard"]["miou"] - metrics["soft"]["miou"]) * 100:+.6f} pp overall, '
                     f'{(metrics["hard"]["small_miou"] - metrics["soft"]["small_miou"]) * 100:+.6f} pp for the seven-class mean, '
                     f'{(metrics["hard"]["per_class_iou"][6] - metrics["soft"]["per_class_iou"][6]) * 100:+.6f} pp for person. '
                     'This small, mixed gain does not provide strong evidence to prioritize Hard retraining over the Global1.2 control. '
                     'The control recommendation is for experimental clarity, not a prediction that Global training will be more accurate.')
        for c in (2, 3, 6):
            st, s = stage['by_gt'][c], alpha['soft']['by_gt'][c]
            if s['count']:
                lines.append(f'{CLASS_NAMES[c]}: target {CLASS_ALPHA[c]}, applied Soft mean {s["mean"]:.6f} (difference {s["mean"] - CLASS_ALPHA[c]:+.6f}); Stage1 recall {st["recall"] * 100:.3f}%, mean GT probability {st["mean_gt_probability"]:.6f}.')
        lines.append('A target/applied-alpha mismatch together with low Stage1 recall/probability is consistent with Hypothesis 3, but does not establish that misclassification is the sole performance bottleneck.')
        lines.append('Review bicycle/motorcycle/person deltas and the seven-class mean alongside aggregate mIoU; these can favor different modes.')
    lines += ['', 'This is an inference-only diagnostic on ONE Soft-trained checkpoint, not a comparison of separately trained methods.',
              'Global1.0 uses H4 weights; it is not the H2 47.2% model. This experiment cannot establish the optimal training method.',
              'No new training is started by this program.', '', '## Integrity and Runtime', '',
              f'- Weight digest before: `{result["model_digest_before"]}`.',
              f'- Weight digest after: `{result["model_digest_after"]}`.',
              f'- Protected original source/log/checkpoint hashes unchanged: {result["protected_files_unchanged"]}.',
              f'- Global1.2 Stage1/Stage2 maximum absolute difference: {result["global12_stage1_stage2_max_abs_difference"]}.',
              f'- Peak GPU allocated/reserved: {result["peak_allocated_gib"]} / {result["peak_reserved_gib"]} GiB.',
              f'- Runtime: {result["elapsed_seconds"]:.2f} seconds.', '']
    return '\n'.join(lines)


def finalize_audited_reproduction(output=OUTPUT_DIR):
    """Accept only a microdifference backed by an exact original-validator audit."""
    output = Path(output)
    result = json.loads((output / 'analysis_results.json').read_text())
    audit = json.loads((output / 'reproduction_audit/reproduction_audit.json').read_text())
    if not audit['passed'] or audit['checkpoint_sha256'] != result['checkpoint']['checkpoint_sha256']:
        raise ValueError('A successful audit of the identical checkpoint is required')
    if protected_files(Path(result['checkpoint']['checkpoint']).parent) != result['protected_sha256']:
        raise ValueError('An original protected file changed since the full evaluation')
    reproduced = reproduction_check(result['metrics']['soft'],
                                    result['checkpoint']['training_validation_record'], result['frames'])
    if not reproduced['passed'] or not result['weights_unchanged']:
        raise ValueError('The complete result does not meet the numerical reproduction tolerance')
    initial = result['reproduction']
    (output / 'initial_strict_reproduction_gate.json').write_text(json.dumps(initial, indent=2) + '\n')
    result.update(status='confirmed', reproduction=reproduced, initial_strict_reproduction_gate=initial,
                  reproduction_audit=audit, finalization_source_sha256=sha256_file(Path(__file__)))
    failure = output / 'failure.json'
    if failure.exists():
        failure.rename(output / 'initial_strict_gate_failure.json')
    write_results(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='SemanticKitti')
    parser.add_argument('--training-dir', type=Path, default=TRAINING_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--max-batches', type=int, default=0, help='Smoke only; 0 evaluates all 4071 frames')
    parser.add_argument('--log-every', type=int, default=50)
    args = parser.parse_args()
    if args.max_batches < 0 or args.log_every < 1:
        parser.error('Invalid batch/progress limit')
    training_dir, output = args.training_dir.resolve(), args.output.resolve()
    if output == training_dir or training_dir in output.parents:
        parser.error('Analysis output must be outside the original training log directory')
    if output.exists():
        parser.error(f'Output already exists: {output}; choose a fresh directory')
    before = protected_files(training_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.fastest = True
    model, arch, data, metadata = load_best_model(training_dir, device)
    original_parser = Parser(root=args.dataset, data_cfg=data, arch_cfg=arch, gt=True, shuffle_train=False)
    if len(original_parser.valid_dataset) != 4071 or original_parser.valid_dataset.is_train:
        raise ValueError('Expected all 4071 non-augmented validation frames')
    loss_context = build_loss_context(arch, data, device, metadata['epoch'])
    output.mkdir(parents=True, exist_ok=False)
    print(json.dumps(dict(checkpoint=metadata['checkpoint'], epoch=metadata['epoch'],
                          selected_state_dict=metadata['selected_state_dict'], device=str(device),
                          output=str(output), max_batches=args.max_batches)), flush=True)
    try:
        result = evaluate(model, original_parser, loss_context, device, output, args.max_batches, args.log_every)
        after = protected_files(training_dir)
        if before != after:
            raise RuntimeError('Protected source/log/checkpoint files changed during analysis')
        result.update(checkpoint=metadata, device=str(device), precision='FP32, AMP disabled',
                      protected_files_unchanged=True, protected_sha256=before,
                      analysis_source_sha256=sha256_file(Path(__file__)),
                      command=sys.argv, date=datetime.now().astimezone().isoformat())
        result['reproduction'] = reproduction_check(result['metrics']['soft'], metadata['training_validation_record'], result['frames'])
        result['status'] = 'smoke_only' if args.max_batches else ('confirmed' if result['reproduction']['passed'] else 'reproduction_failed')
        expected = metadata['training_validation_record']
        actual = result['alpha_stats']['soft']['overall']
        result['alpha_log_consistency'] = dict(observed_cells_delta=actual['count'] - expected['observed_cells'],
            **{key + '_delta': actual[key] - expected[key] for key in ('mean', 'std', 'min', 'max')},
            histogram_percentage_deltas=[100 * n / actual['count'] - list(expected['histogram_pct'].values())[i]
                                         for i, n in enumerate(result['alpha_stats']['soft']['histogram'])])
        write_results(output, result)
        print(json.dumps(dict(status=result['status'], frames=result['frames'], reproduction=result['reproduction'],
                              metrics={m: {k: v for k, v in x.items() if k not in ('per_class_iou', 'confusion_pred_rows_gt_columns')}
                                       for m, x in result['metrics'].items()}, output=str(output))), flush=True)
        if result['status'] == 'reproduction_failed':
            raise RuntimeError('Full Soft reproduction failed; comparison outputs are provisional')
    except Exception as error:
        (output / 'failure.json').write_text(json.dumps(dict(error=f'{type(error).__name__}: {error}'), indent=2) + '\n')
        raise
    finally:
        iterator = getattr(original_parser.get_valid_set(), '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()


if __name__ == '__main__':
    main()
