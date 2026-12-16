"""Evaluate one PNOnly best EMA with fixed 1.0 and with lab D.2b Soft."""
import argparse
import json
from pathlib import Path

from loguru import logger
import torch
import yaml

from train_pointnet_c2_pnonly import ARCH, LABELS, Trainer
from lib.utils.ioueval import iouEval

# Unchanged lookup and map builder from lab_desk 3142b59e, ClassAlpha.py.
CLASS_NAMES = (
    "unlabeled", "car", "bicycle", "motorcycle", "truck", "other-vehicle",
    "person", "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
)
ALPHA_TABLE = (1.2, 1.0, 1.6, 1.2, 1.6, 1.6, .6, .8, 1.2, .8,
               .6, .8, 1.6, 1.1, 1.6, 1.6, 1.0, 1.6, 1.3, 1.3)

# Archived epoch-18 C.2 IoUs in CLASS_NAMES order, at their published precision:
# 396385a5:config/arch/sjnet_pointnet_gated_local3_spatial_alpha_stablelr.yaml
C2_CLASS_IOU = (0., .912672, .203021, .369755, .674159, .293603, .415712,
                .471364, 0., .931, .480234, .792, .023, .831, .276, .809339,
                .429, .782028, .479191, .483528)


def build_alpha_maps(stage1_logits, observation_mask):
    """Both assignments use the same RAW logits; no labels/postprocessing."""
    if stage1_logits.ndim != 4 or stage1_logits.shape[1] != 20:
        raise ValueError("Expected main semantic logits [B,20,H,W]")
    if not torch.isfinite(stage1_logits).all():
        raise ValueError("Non-finite stage1 logits")
    if observation_mask.ndim == 3:
        observation_mask = observation_mask.unsqueeze(1)
    shape = (stage1_logits.shape[0], 1, *stage1_logits.shape[2:])
    if observation_mask.shape != shape or observation_mask.device != stage1_logits.device:
        raise ValueError("Observation mask must match [B,1,H,W] and logits device")
    if not torch.isfinite(observation_mask).all():
        raise ValueError("Non-finite observation mask")
    table = stage1_logits.new_tensor(ALPHA_TABLE)
    hard = table[stage1_logits.argmax(dim=1)].unsqueeze(1)
    soft = (stage1_logits.softmax(dim=1) * table.view(1, 20, 1, 1)).sum(dim=1, keepdim=True)
    observed = observation_mask > 0
    return torch.where(observed, hard, 1.2), torch.where(observed, soft, 1.2)



class SoftInference(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, inputs):
        stage1 = self.model.inference_alpha(inputs, 1.2)["logits"]
        _, soft = build_alpha_maps(stage1, inputs[:, 16:17])
        return self.model.inference_alpha(inputs, soft)


def load_best(path, arch, data):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("experiment") != "C.2-PNOnly" or state.get("model_name") != arch["model"]["name"]
            or state.get("epoch") != state.get("best_val_epoch") or "model_ema" not in state
            or state.get("arch_cfg") != arch or state.get("data_cfg") != data
            or state.get("context_mask") != "c2" or "model_train" not in state):
        raise ValueError("Expected native PNOnly best EMA checkpoint and matching config")
    return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--dataset", required=True)
    cli.add_argument("--batch-size", type=int, choices=(2, 3),
                     help="Match the batch size used to train the checkpoint.")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    arch, data = [yaml.safe_load(path.read_text()) for path in (ARCH, LABELS)]
    if args.batch_size is not None:
        arch["train"]["batch_size"] = args.batch_size
    saved = load_best(args.checkpoint, arch, data)
    args.output.mkdir(parents=True, exist_ok=False)
    t = Trainer(arch, data, args.dataset, str(args.output), logger, evaluation_only=True)
    try:
        model = t.model.module if t.multi_gpu else t.model
        weights = {name.removeprefix("module."): value for name, value in saved["model_ema"].items()}
        model.load_state_dict(weights, strict=True)
        t.current_epoch = saved["epoch"]
        del saved, weights
        ratio = min(1.0, max(0.0, (60 - t.current_epoch) / 10))
        t.w_aux2, t.w_aux4 = 0.30 * ratio, 0.15 * ratio
        parser = t.parser
        names = tuple(parser.get_xentropy_class_string(i) for i in range(20))
        if (parser.valid_sequences != [8] or len(parser.valid_dataset) != 4071 or names != CLASS_NAMES
                or [i for i, ignored in data["learning_ignore"].items() if ignored] != [0]):
            raise ValueError("Expected lab sequence 08, 4071 frames, original learning IDs")
        results = {}
        for name, predictor in (("fixed_1", model), ("soft", SoftInference(model))):
            if t.multi_gpu:
                predictor = torch.nn.DataParallel(predictor)
            t.validate(parser.get_valid_set(), predictor.eval(), iouEval(20,t.device,[0]), parser.get_xentropy_class_string)
            results[name] = t.last_metrics
        results["checkpoint"] = str(args.checkpoint)
        results["batch_size"] = arch["train"]["batch_size"]
        results["context_mask"] = t.context_mask
        results["frames"] = len(parser.valid_dataset)
        results["miou_comparison"] = {"C.2 Hybrid": .508252934833837, "D.2b Hybrid": .5097046791309,
                                      "C.2-PNOnly": results["fixed_1"]["miou"],
                                      "C.2-PNOnly + Soft": results["soft"]["miou"]}
        results["fixed_minus_archived_c2_class_iou"] = {
            name: results["fixed_1"]["class_iou"][name] - C2_CLASS_IOU[i]
            for i, name in enumerate(CLASS_NAMES) if i}
        results["soft_minus_fixed_class_iou"] = {
            name: results["soft"]["class_iou"][name] - results["fixed_1"]["class_iou"][name]
            for name in CLASS_NAMES[1:]}
        (args.output/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    finally:
        t.writer.close()


if __name__ == "__main__":
    main()
