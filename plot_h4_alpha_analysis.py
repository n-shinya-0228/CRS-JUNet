"""Create exportable figures from the completed, confirmed H4 alpha analysis."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    result = json.loads((args.directory / 'analysis_results.json').read_text())
    if result['status'] != 'confirmed':
        raise ValueError('Figures require the full, reproduced analysis')
    names = ('global1.0', 'global1.2', 'hard', 'soft')
    labels = ('Global 1.0', 'Global 1.2', 'Hard', 'Soft')
    colors = ('#737373', '#247c65', '#ce8f25', '#4979b5')
    class_names = ('car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle', 'person',
                   'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
                   'other-ground', 'building', 'fence', 'vegetation', 'trunk',
                   'terrain', 'pole', 'traffic-sign')
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    x, width = np.arange(19), 0.19
    for i, (mode, label, color) in enumerate(zip(names, labels, colors)):
        ax.bar(x + (i - 1.5) * width,
               np.asarray(result['metrics'][mode]['per_class_iou'][1:]) * 100,
               width=width, label=label, color=color)
    ax.set_xticks(x, class_names, rotation=55, ha='right')
    ax.set(ylabel='IoU (%)', title='One Soft-trained H4 checkpoint: inference alpha comparison', ylim=(0, 100))
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(ncol=4)
    fig.savefig(args.directory / 'classwise_iou_comparison.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    soft = result['alpha_stats']['soft']
    percentages = np.asarray(soft['histogram']) / soft['overall']['count'] * 100
    axes[0].bar(0.65 + np.arange(10) / 10, percentages, width=0.09, color=colors[3])
    axes[0].set(title='Soft: observed-cell alpha histogram', xlabel='Applied alpha', ylabel='Cells (%)', xlim=(0.55, 1.65))
    hard = result['alpha_stats']['hard']
    values = [float(v) for v in hard['alpha_usage_counts']]
    percentages = np.asarray(list(hard['alpha_usage_counts'].values())) / hard['overall']['count'] * 100
    axes[1].bar(values, percentages, width=0.06, color=colors[2])
    axes[1].set(title='Hard: observed-cell alpha usage', xlabel='Applied alpha', ylabel='Cells (%)', xlim=(0.55, 1.65))
    axes[1].set_xticks(values)
    for ax in axes:
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(args.directory / 'alpha_histogram.png', dpi=180)
    plt.close(fig)

    small = (2, 3, 6, 7, 8, 18, 19)
    targets = np.asarray(result['checkpoint']['class_alpha'])[list(small)]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    x = np.arange(len(small))
    ax.bar(x - 0.24, targets, width=0.24, color='#737373', label='Table target')
    for offset, mode, color in ((0.0, 'hard', colors[2]), (0.24, 'soft', colors[3])):
        means = [result['alpha_stats'][mode]['by_gt'][c]['mean'] for c in small]
        ax.bar(x + offset, [np.nan if v is None else v for v in means], width=0.24, color=color, label=mode.capitalize())
    for i, c in enumerate(small):
        if not result['alpha_stats']['soft']['by_gt'][c]['count']:
            ax.text(i, 0.53, 'No GT cells', ha='center', fontsize=8)
    ax.set_xticks(x, [class_names[c - 1] for c in small], rotation=20, ha='right')
    ax.set(ylabel='Mean alpha on observed GT cells', ylim=(0, 1.75),
           title='Target versus applied alpha: small classes')
    ax.legend(ncol=3)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(args.directory / 'gt_class_alpha_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
