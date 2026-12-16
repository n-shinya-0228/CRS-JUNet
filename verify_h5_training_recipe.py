"""Execute the H2/H5 optimizer and scheduler source without training or data loading."""

import ast
import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import torch
from torch import nn
import yaml


ROOT = Path(__file__).resolve().parent
SELECTED_EPOCHS = (0, 1, 2, 3, 5, 10, 24, 50, 75, 99)


def optimizer_scheduler_source(path):
    tree = ast.parse(Path(path).read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Trainer')
    init = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == '__init__')

    def assigns(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
            and target.value.id == 'self' and target.attr == name for target in node.targets
        )

    start = next(i for i, node in enumerate(init.body) if assigns(node, 'optimizer'))
    end = next(i for i, node in enumerate(init.body) if assigns(node, 'scheduler'))
    return ast.Module(body=copy.deepcopy(init.body[start:end + 1]), type_ignores=[])


def scheduler_trace(module_name, config):
    trainer_dir = str(ROOT / 'lib' / 'trainer')
    if trainer_dir not in sys.path:
        sys.path.insert(0, trainer_dir)
    module = importlib.import_module(module_name)
    source = optimizer_scheduler_source(module.__file__)
    holder = SimpleNamespace(
        ARCH=copy.deepcopy(config), model=nn.ParameterList([nn.Parameter(torch.tensor(1.0))])
    )
    namespace = dict(vars(module), self=holder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        exec(compile(source, str(module.__file__), 'exec'), namespace)
        used_lrs = []
        for _ in range(config['train']['max_epochs']):
            # train_epoch uses this LR; the real epoch loop steps only afterwards.
            used_lrs.append(holder.optimizer.param_groups[0]['lr'])
            holder.scheduler.step()
    return dict(
        used_lrs=used_lrs, terminal_lr=holder.optimizer.param_groups[0]['lr'],
        optimizer=type(holder.optimizer).__name__,
        optimizer_defaults=holder.optimizer.defaults,
        milestones=list(holder.scheduler._milestones),
        warnings=sorted({str(item.message) for item in caught}),
        optimizer_steps=0, training_batches=0,
    )


def verify_recipe():
    h2_path = ROOT / 'config/arch/sjnet_pointnet17_local3x3.yaml'
    h5_path = ROOT / 'config/arch/sjnet_pointnet17_fixedalpha12.yaml'
    h2 = yaml.safe_load(h2_path.read_text())
    h5 = yaml.safe_load(h5_path.read_text())
    normalized = copy.deepcopy(h5)
    normalized['model']['name'] = h2['model']['name']
    assert normalized == h2, 'H2/H5 config differs beyond model.name'
    traces = {
        'H2': scheduler_trace('trainer_PointNetOnly_Local3x3', h2),
        'H5': scheduler_trace('trainer_PointNetOnly_FixedAlpha12', h5),
    }
    assert traces['H2'] == traces['H5'], 'Actual optimizer/scheduler traces differ'
    return dict(
        status='passed', config_identical_except_model_name=True,
        all_100_epoch_lrs_identical=True, lr_recorded_before_epoch_end_step=True,
        selected_epochs=[dict(epoch=epoch, H2=traces['H2']['used_lrs'][epoch],
                              H5=traces['H5']['used_lrs'][epoch], identical=True)
                         for epoch in SELECTED_EPOCHS],
        traces=traces,
    )


if __name__ == '__main__':
    print(json.dumps(verify_recipe(), indent=2, sort_keys=True))
