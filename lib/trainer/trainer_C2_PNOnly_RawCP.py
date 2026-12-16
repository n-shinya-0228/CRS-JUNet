"""Matched raw training adapter; the cached PNOnly validator and epoch loop are inherited."""
import copy
import hashlib
from itertools import islice
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_pointnet_c2_pnonly import Trainer
from lib.dataset.SemanticKitti_PointNet_BasicRawCopyPaste_E1c import SemanticKitti
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import raw_collate
from lib.utils.pnonly_rawcp import Counts, augment, frozen, regenerate
from lib.utils.raw_point_copy_paste_e0c import stable_seed


def digest(model):
    h = hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class RawTrainer(Trainer):
    def __init__(self, arch, data, dataset, log, logger):
        super().__init__(arch, data, dataset, log, logger)
        if not self.gpu or self.multi_gpu or self.w_paste != 0:
            raise ValueError("Expected one CUDA GPU and unweighted paste loss")
        self.raw_cfg = arch["raw_copy_paste"]
        self.cached_reference = copy.copy(self.parser.train_dataset)
        self.cached_reference.is_train = False
        self.raw = SemanticKitti(dataset, data, self.raw_cfg, enabled=self.raw_cfg["enabled"])
        self.encoder = frozen(self.device)
        self.initial_hash = digest(self.model)
        loader = DataLoader(self.raw, batch_size=2, shuffle=True, drop_last=True,
                            num_workers=arch["train"]["workers"], collate_fn=raw_collate,
                            generator=torch.Generator())
        self.parser.trainloader = loader
        self.parser.train_dataset = self.raw
        logger.info("Raw TRAIN Basic={} probability={} max=3; validation cached CP=0; init {}",
                    self.raw.enabled, self.raw_cfg["probability"], self.initial_hash)

    def train_epoch(self, train_loader, model, optimizer, epoch, evaluator, color_fn, report=3000,
                    *, limit=None):
        self.raw.epoch = epoch  # workers recreated at iterator construction
        train_loader.generator.manual_seed(stable_seed(epoch, 0, "scan_order"))
        model.train()
        evaluator.reset()
        counts, order = Counts(), hashlib.sha256()
        total_loss = total_acc = total_iou = 0.
        peak = reserved = 0
        diagnostics = []
        for i, samples in enumerate(islice(train_loader, limit)):
            inputs = []
            for s in samples:
                order.update((s["scan_id"]+"\n").encode())
                values = regenerate(s, self.encoder, self.DATA["learning_map"])
                if not self.raw.enabled and values[-1].any():
                    raise ValueError("OFF generated paste cells")
                values, lost = augment(values, s["augmentation_seed"])
                counts.add(s, values[-1], lost)
                inputs.append(values)
                peak = max(peak, torch.cuda.max_memory_allocated())
                reserved = max(reserved, torch.cuda.max_memory_reserved())
            point, mask, label, height, paste = [torch.stack(z).to(self.device) for z in zip(*inputs)]
            x = torch.cat([point, mask], 1)
            boundary = self._compute_boundary_gt(label) * mask
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs = model(x)
                loss = self._mix_losses(outs, label, boundary, mask, paste_mask=paste)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite segmentation loss")
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            if limit is not None:
                grad = model.point_context.local[0].conv.weight.grad
                norm = grad.float().norm().item()
                if (not 0 < norm < float("inf") or any(p.grad is not None for p in self.encoder.parameters())
                        or not all(torch.isfinite(v).all() for v in outs.values())
                        or tuple(x.shape) != (2,17,512,512) or tuple(outs["logits"].shape) != (2,20,512,512)):
                    raise RuntimeError("RawCP smoke shape/gradient failure")
                diagnostics.append(dict(loss=loss.item(), ring_grad=norm, input=list(x.shape),
                                        logits=list(outs["logits"].shape)))
            self.scaler.step(optimizer)
            self.scaler.update()
            self._update_ema()
            with torch.no_grad():
                preds = outs["logits"].argmax(1)
                low = height * 5. + 1. < -.8
                preds[(preds == 7) & low] = 2
                preds[(preds == 8) & low] = 3
                evaluator.addBatch(preds, label)
                total_acc += evaluator.getacc().item()
                total_iou += evaluator.getIoU()[0].item()
                total_loss += loss.item()
            peak = max(peak, torch.cuda.max_memory_allocated())
            reserved = max(reserved, torch.cuda.max_memory_reserved())
            if i % report == 0:
                self.logger.info("Epoch {} [{}/{}] loss {:.5f}, applied objects {}",
                                 epoch, i, len(train_loader), loss.item(), counts.t["objects"])
            del outs, loss, x, point, mask, label, height, paste, inputs, boundary, preds
        n = counts.t["scans"]//2
        if n != (len(train_loader) if limit is None else limit):
            raise RuntimeError("Incomplete training epoch")
        self.raw_stats = dict(epoch=epoch, **counts.result(), scan_order_sha256=order.hexdigest(),
                              peak_allocated_GiB=peak/2**30, peak_reserved_GiB=reserved/2**30,
                              diagnostics=diagnostics)
        with (Path(self.log)/"cp_stats.jsonl").open("a") as f:
            f.write(json.dumps(self.raw_stats, allow_nan=False)+"\n")
        return total_acc/n, total_iou/n, total_loss/n, 0.
