"""Home C.2-PNOnly updates with the lab's E.1e raw-cloud placement policy."""
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_c2_pnonly_rawcp import digest
from train_pointnet_c2_pnonly import Trainer
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti, raw_collate
from lib.utils.pnonly_rawcp import Counts, augment, encoder_precision, frozen, regenerate
from lib.utils.raw_point_copy_paste_e0c import stable_seed
from lib.utils.raw_point_copy_paste_e1e import CLASSES, CombinedDonors, augment as place


class NineCounts(Counts):
    def __init__(self):
        super().__init__()
        self.classes = {str(c):Counter(attempts=0,objects=0,points=0) for c in CLASSES}
        self.usage = {c:Counter() for c in CLASSES}
        self.hist = Counter({i:0 for i in range(1,4)})
        self.scores = Counter()
        self.by_class_reject = Counter()

    def add(self,s,paste,lost):
        super().add(s,paste,lost)
        placements = s["placement"] or []
        if placements:
            self.hist[len(placements)] += 1
        for p in placements:
            self.usage[p["learning_id"]][p["donor_id"]] += 1
            for k in ("overlap","visibility","context"):
                self.scores[k] += p[k]
        self.by_class_reject.update(s["stats"].get("class_rejections",{}))


class PaperTrainer(Trainer):
    def __init__(self,arch,data,dataset,log,logger):
        super().__init__(arch,data,dataset,log,logger)
        if not self.gpu or self.multi_gpu or self.w_paste != 0 or not self.use_ema:
            raise ValueError("Expected single-GPU unweighted paste loss and EMA")
        self.cp = arch["raw_copy_paste"]
        self.raw = SemanticKitti(dataset,data,self.cp,enabled=False)
        self.donors = CombinedDonors(self.raw.database,self.cp["new_database"])
        self.encoder = frozen(self.device)
        self.initial_hash = digest(self.model)
        self.parser.trainloader = DataLoader(self.raw,batch_size=2,shuffle=True,drop_last=True,
                num_workers=arch["train"]["workers"],collate_fn=raw_collate,generator=torch.Generator())
        self.parser.train_dataset = self.raw
        self.cumulative = {c:set() for c in CLASSES}
        self.best_extra = {}

    def prepare(self,s):
        with encoder_precision():
            place(s,self.donors,self.DATA["learning_map"],self.cp,self.device)

    def train_epoch(self,train_loader,model,optimizer,epoch,evaluator,color_fn,report=3000,*,limit=None):
        self.raw.epoch = epoch
        train_loader.generator.manual_seed(stable_seed(epoch,0,"scan_order"))
        model.train()
        evaluator.reset()
        counts,order = NineCounts(),hashlib.sha256()
        total_loss = total_acc = total_iou = 0.
        peak = reserved = 0
        diagnostics = []
        for i,samples in enumerate(islice(train_loader,limit)):
            inputs = []
            for s in samples:
                order.update((s["scan_id"]+"\n").encode())
                self.prepare(s)
                values = regenerate(s,self.encoder,self.DATA["learning_map"])
                peak = max(peak,torch.cuda.max_memory_allocated())
                reserved = max(reserved,torch.cuda.max_memory_reserved())
                counts.t["paste_cells_before_aug"] += int(values[-1].sum())
                values,lost = augment(values,s["augmentation_seed"])
                counts.add(s,values[-1],lost)
                inputs.append(values)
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
                norm = model.point_context.local[0].conv.weight.grad.float().norm().item()
                if (not 0 < norm < float("inf") or not torch.isfinite(x).all()
                        or not all(v.isfinite().all() for v in outs.values())
                        or tuple(x.shape)!=(2,17,512,512) or tuple(outs["logits"].shape)!=(2,20,512,512)):
                    raise RuntimeError("Nonfinite or incorrect training inputs/outputs/gradients")
                diagnostics.append(dict(loss=loss.item(),ring_grad=norm,input=list(x.shape)))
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
            peak = max(peak,torch.cuda.max_memory_allocated())
            reserved = max(reserved,torch.cuda.max_memory_reserved())
            if i % report == 0:
                self.logger.info("Epoch {} [{}/{}] loss {:.5f}, pasted objects {}",epoch,i,len(train_loader),
                                 loss.item(),counts.t["objects"])
            del outs, loss, x, point, mask, label, height, paste, inputs, boundary, preds
        n = counts.t["scans"]//2
        if n != (len(train_loader) if limit is None else limit):
            raise RuntimeError("Incomplete epoch")
        coverage = {}
        for c,uses in counts.usage.items():
            size = len(self.donors.groups[c])
            self.cumulative[c].update(uses)
            coverage[c] = dict(registered=size,unique=len(uses),rate=len(uses)/size,
                    cumulative_unique=len(self.cumulative[c]),cumulative_rate=len(self.cumulative[c])/size)
        usage_file = Path(self.log)/f"donor_usage_{epoch:02}.json"
        usage_file.write_text(json.dumps(counts.usage))
        self.raw_stats = dict(epoch=epoch,**counts.result(),successful_scan_histogram=counts.hist,
                application_rate=counts.t["successful_scans"]/counts.t["scans"],
                mean_per_object={k:counts.scores[k]/counts.t["objects"] if counts.t["objects"] else None
                                 for k in ("context","overlap","visibility")},
                class_rejections=counts.by_class_reject,coverage=coverage,donor_counts_file=usage_file.name,
                peak_allocated_GiB=peak/2**30,peak_reserved_GiB=reserved/2**30,
                scan_order_sha256=order.hexdigest(),diagnostics=diagnostics)
        with (Path(self.log)/"cp_stats.jsonl").open("a") as f:
            f.write(json.dumps(self.raw_stats,allow_nan=False)+"\n")
        return total_acc/n,total_iou/n,total_loss/n,0.

    def validate(self,val_loader,model,evaluator,class_func):
        result = super().validate(val_loader,model,evaluator,class_func)
        row = self.last_metrics
        for key,classes in (("cp5_miou",CLASSES[:5]),("cp9_miou",CLASSES)):
            row[key] = sum(row["class_iou"][class_func(c)] for c in classes)/len(classes)
        for k in ("accuracy","miou","loss","small_miou","cp5_miou","cp9_miou"):
            self.writer.add_scalar("validation/"+k,row[k],self.current_epoch)
        for c in range(1,20):
            self.writer.add_scalar("validation/class_iou/"+class_func(c),row["class_iou"][class_func(c)],self.current_epoch)
        path = Path(self.log)/"validation_metrics.jsonl"
        lines = path.read_text().splitlines()
        if json.loads(lines[-1])["epoch"]!=row["epoch"]:
            raise RuntimeError("Unexpected validation epoch")
        lines[-1] = json.dumps(row,allow_nan=False)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines)+"\n")
        tmp.replace(path)
        return result

    def _save_checkpoint(self,epoch,best_train_iou,best_val_iou,is_best=False):
        super()._save_checkpoint(epoch,best_train_iou,best_val_iou,is_best)
        if is_best or self.last_metrics["epoch"] != epoch:
            return
        state = None
        for name,key in (("best_small","small_miou"),("best_cp9","cp9_miou")):
            score = self.last_metrics[key]
            if score <= self.best_extra.get(key,-1):
                continue
            if state is None:
                state = torch.load(Path(self.log)/"latest.path",map_location="cpu",mmap=True,weights_only=True)
                state["model_train"],state["model"] = state["model"],state["model_ema"]
            state["selection"] = dict(metric=key,score=score,epoch=epoch)
            path = Path(self.log)/(name+".path")
            tmp = path.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(path)
            self.best_extra[key] = score
