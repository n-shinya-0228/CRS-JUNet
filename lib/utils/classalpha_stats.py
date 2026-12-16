"""Streaming H4 alpha diagnostics over observed cells, without retaining batches."""

import torch

from lib.models.SJNet3_PointNetOnly_ClassAlpha import CLASS_ALPHA


class AlphaMapStats:
    def __init__(self, mode):
        self.mode = mode
        self.count = 0
        self.moments = None

    @torch.no_grad()
    def update(self, alpha_map, mask, stage1_logits):
        observed = mask.detach() > 0
        values = alpha_map.detach()[observed].float()
        if not values.numel():
            return
        if self.moments is None:
            self.moments = torch.zeros(2, dtype=torch.float64, device=values.device)
            self.minimum = values.new_tensor(float('inf'))
            self.maximum = values.new_tensor(-float('inf'))
            self.histogram = values.new_zeros(10)
            self.class_counts = torch.zeros(20, dtype=torch.long, device=values.device)
        self.count += values.numel()
        precise = values.double()
        self.moments += torch.stack((precise.sum(), precise.square().sum()))
        self.minimum = torch.minimum(self.minimum, values.min())
        self.maximum = torch.maximum(self.maximum, values.max())
        self.histogram += torch.histc(values, bins=10, min=0.6, max=1.6)
        predictions = stage1_logits.detach().argmax(dim=1)[observed.squeeze(1)]
        self.class_counts += torch.bincount(predictions, minlength=20)

    def summary(self):
        result = dict(alpha_mode=self.mode, observed_cells=self.count,
                      mean=None, std=None, min=None, max=None,
                      histogram_pct={}, alpha_usage_pct={}, stage1_argmax_pct={})
        if not self.count:
            return result
        total, squares = self.moments.cpu().tolist()
        mean = total / self.count
        result.update(mean=mean, std=max(squares / self.count - mean * mean, 0.0) ** 0.5,
                      min=self.minimum.item(), max=self.maximum.item())
        result['histogram_pct'] = {
            f'{0.6 + i * 0.1:.1f}_{0.7 + i * 0.1:.1f}': 100.0 * count / self.count
            for i, count in enumerate(self.histogram.cpu().tolist())
        }
        counts = self.class_counts.cpu().tolist()
        result['stage1_argmax_pct'] = {
            str(i): 100.0 * count / self.count for i, count in enumerate(counts)
        }
        if self.mode == 'hard':
            result['alpha_usage_pct'] = {
                f'{alpha:.1f}': 100.0 * sum(counts[c] for c, a in enumerate(CLASS_ALPHA) if a == alpha) / self.count
                for alpha in sorted(set(CLASS_ALPHA))
            }
        return result
