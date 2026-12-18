"""E.1h: E.1e recipe, E.1g sparse regeneration and AMP recovery, raw Validation."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

import train_pointnet_e1g as g
from train_pointnet_e1g import (
    CLASS_NAMES, SummaryWriter, atomic_checkpoint, atomic_json, best_metrics,
    deterministic_encoder, group_scores, iouEval, logger, np, reconstruct, sha256,
    summarize_cp, torch, yaml,
)
from train_pointnet_paper_e1f import BASE
from trainer_PointNet_RawCopyPaste_E1 import augmentation
from lib.utils.raw_point_copy_paste_e0b import apply_dropout
from evaluate_pointnet_fixed_alpha_sensitivity import original_predictions

RUN = Path("logs/SJNet3_PointNet_stepE1h_optimized_baseline")
CONFIG = Path("config/arch/sjnet_pointnet_e1h_baseline.yaml")
FILES = [str(CONFIG), "train_pointnet_e1h.py", "verify_pointnet_e1h.py"]


def read(path):
    return json.loads(path.read_text())


def recipe():
    _, data, hashes = g.recipe()
    verified = read(g.RUN/"verification.json")
    if verified["status"] != "PASS" or hashes != verified["hashes"]:
        raise ValueError("E.1g verification inputs changed")
    arch = yaml.safe_load((BASE/"training_config.yaml").read_text())
    if data != yaml.safe_load((BASE/"dataset_config.yaml").read_text()):
        raise ValueError("Dataset differs from E.1e")
    overlay = yaml.safe_load(CONFIG.read_text())
    arch["train"]["early_stopping"].update(overlay["train"].pop("early_stopping"))
    for key in ("train", "model", "copy_paste"):
        arch[key].update(overlay.pop(key))
    arch.update(overlay)
    if arch["validation_standard"] != "D" or arch["train"]["early_stopping"]["enabled"]:
        raise ValueError("Expected D and no early stopping")
    return arch, data, {**hashes, **{p:sha256(p) for p in FILES}}


def cache_location(spec, count):
    # Refuse missing/foreign generations before ScanCache could create any directory.
    verified = read(g.RUN/"verification.json")
    parent = Path(verified["cache_parent"])
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    root = parent/key
    if (parent.resolve().parent != (g.RUN/"cache_generations").resolve()
            or key != verified["cache"]["key"] or verified["cache"]["scans"] != count
            or read(root/"complete.json") != verified["cache"]
            or read(root/"spec.json") != json.loads(json.dumps(spec))):
        raise ValueError("Incompatible E.1g cache; do not regenerate")
    return parent


def augment_input(result, seed, cfg):
    if cfg == {"probability": .5, "rate": .1}:
        return augmentation(result, seed)
    # Keep the same roll/flip and generator draw order for future rate comparisons.
    gen = torch.Generator().manual_seed(seed)
    shift = int(torch.randint(0, 512, (1,), generator=gen))
    items = tuple(torch.roll(result[k], shift, -1) for k in ("hybrid24", "label", "paste_mask"))
    if torch.rand(1, generator=gen).item() > .5:
        items = tuple(x.flip(-1) for x in items)
    if torch.rand(1, generator=gen).item() > 1 - cfg["probability"]:
        keep = torch.rand((512, 512), generator=gen) > cfg["rate"]
        items = apply_dropout(*items, keep, policy="legacy_denoising")
    return items


def scores(ev):
    miou, iou = ev.getIoU()
    classes = {CLASS_NAMES[i]:float(iou[i]) for i in range(1,20)}
    return dict(miou=float(miou), accuracy=float(ev.getacc()), class_iou=classes,
                miou_cp5=sum(classes[CLASS_NAMES[i]] for i in range(2,7))/5,
                **group_scores(classes))


def comparison(history):
    def average(rows):
        return {k:average([r[k] for r in rows]) for k in rows[0]} if isinstance(
            rows[0], dict) else sum(rows)/len(rows)
    keys = ("miou","accuracy","miou_cp5","miou_cp9","miou_small7","loss","validation_components",
            "training_loss","training_final_miou","training_components","class_iou","training_class_iou")
    return dict(best=best_metrics(history), last=history[-1],
                last5_mean=average([{k:r[k] for k in keys} for r in history[-5:]]))


class Trainer(g.Trainer):
    def __init__(self, arch, data, output, hashes):
        previous = read(g.RUN/"metadata.json")["identity"]
        spec = g.signature(previous["encoder"], data["learning_map"])
        parent = cache_location(spec, len(previous["raw_train_manifest"]))
        super().__init__(arch, data, output, hashes, cache_parent=parent)
        for k in ("initial_state_sha256","raw_train_manifest","validation_manifest_sha256",
                  "encoder","cache_key","db_manifest"):
            if json.loads(json.dumps(self.identity[k])) != previous[k]:
                raise ValueError("Unexpected change: "+k)
        self.identity["mode"] = "E.1h"
        for model in (self.model, self.ema_model):
            for layer in model.modules():
                if isinstance(layer, torch.nn.Dropout2d):
                    layer.p = arch["model"]["dropout"]

    def pack(self, epoch, next_batch, partial):
        return dict(super().pack(epoch, next_batch, partial), experiment="E.1h")

    @torch.no_grad()
    def validate(self, *, smoke=False):
        self.ema_model.eval()
        off, on = (iouEval(20,self.device,[0]) for _ in range(2))
        self.validation_components = Counter()
        total, scans = 0., 0
        try:
            for batch in self.val_loader():
                x = torch.cat((batch[0],batch[1].float()), 1).to(self.device)
                labels = batch[2].long().to(self.device)
                outputs = self.ema_model(x)
                logits = outputs["logits"]
                loss = self._mix_losses(outputs, labels, self.boundary(labels,x[:,23:24]), x[:,23:24])
                if not torch.isfinite(loss) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                    raise RuntimeError("Invalid FP32 validation")
                total += float(loss)*len(x)
                scans += len(x)
                off.addBatch(logits.argmax(dim=1), labels)
                on.addBatch(original_predictions(logits,x[:,:23]), labels)
                if smoke:
                    break
            if scans != (3 if smoke else 4071):
                raise RuntimeError("Incomplete validation")
            return dict(**scores(off), validation_standard="D", height_on_A=scores(on),
                        scans=scans, loss=total/scans,
                        validation_components={k:v/scans for k,v in self.validation_components.items()})
        finally:
            self.validation_components = None

    def batch_input(self,batch):
        if self.prepared is not None: return self.prepared
        samples=[]
        for s in batch:
            with deterministic_encoder():
                t=time.perf_counter()
                base=self.cache.get(s["scan_id"],s["points"],s["packed"],self.encoder,self.data["learning_map"])
                read=time.perf_counter()-t
                self.prepare(s)
                t=time.perf_counter()
                r=reconstruct(base,s["points"],s["packed"],s["paste_points"],self.encoder,self.data["learning_map"])
                s["stats"].update(regeneration_seconds=time.perf_counter()-t+read,new_observed_cells=r["new_cells"],
                                  cache_read=read,dirty=r["dirty"],expanded=r["expanded"],reused=r["reused"])
            samples.append(augment_input(r,s["augmentation_seed"],self.arch["cell_dropout"]))
        self.prepared=tuple(torch.stack(v).to(self.device) for v in zip(*samples))
        assert self.prepared[0].shape==(len(batch),24,512,512)
        self.forward_rng=(torch.get_rng_state(),torch.cuda.get_rng_state(self.device))
        return self.prepared

    def restore(self,path):
        s=torch.load(path,map_location="cpu",weights_only=False)
        if s["experiment"]!="E.1h" or s["identity"]!=self.identity: raise ValueError("Resume identity mismatch")
        self.model.load_state_dict(s["model_train"]); self.ema_model.load_state_dict(s["model_ema"])
        self.optimizer.load_state_dict(s["optim"]); self.scheduler.load_state_dict(s["scheduler"])
        self.scaler.load_state_dict(s["scaler"]); self.early_stopping.load_state_dict(s["early_stopping"])
        for k in ("next_epoch","next_batch","partial","history","epoch_reports","elapsed_seconds"):
            setattr(self,k,s[k])
        self.cover.restore(s["coverage"]); self.counts=s["cp_counts"]; self.stats_epoch=self.cover.epoch
        py,np_rng,cpu,gpu=s["rng"]
        random.setstate(py); np.random.set_state(np_rng); torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(gpu)
        self.set_epoch_weights(self.next_epoch)
        self.export(self.next_batch,self.partial is None)

    def train(self, *, extend=False):
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_:setattr(self,"interrupted",True))
        if not self.next_epoch and not self.next_batch:
            atomic_checkpoint(self.output/"epoch0_random_init.path",dict(model=self.model.state_dict(),state_sha256=self.initial_hash,seed=0))
        epochs=self.arch["train"]["max_epochs"]
        stop = epochs if extend else self.arch["comparison_end_epoch"] + 1
        if self.next_epoch >= stop:
            raise ValueError("Comparison complete. Review results before --extend")
        for epoch in range(self.next_epoch,stop):
            clock=time.monotonic()
            self.set_epoch_weights(epoch)
            lr=self.optimizer.param_groups[0]["lr"]
            logger.info(f"Epoch {epoch:02} | Learning rate: {lr:.6e} | Early stopping OFF")
            ev=iouEval(20,self.device,[0])
            m=dict(scans=0,loss=0.,acc=0.,iou=0.,cp=[],components=Counter())
            previous_seconds=0.
            if self.partial:
                m=self.partial["meters"];ev.conf_matrix.copy_(self.partial["confusion"])
                previous_seconds=self.partial["epoch_seconds"]
            for i,batch in enumerate(self.loader(epoch,self.next_batch),self.next_batch):
                loss,pred,labels,_=self.update(batch)
                ev.addBatch(pred,labels);acc=float(ev.getacc());iou=float(ev.getIoU()[0])
                n=len(batch);m["scans"]+=n
                for k,v in (("loss",loss),("acc",acc),("iou",iou)): m[k]+=v*n
                m["components"].update({k:v*n for k,v in self.last_components.items()})
                m["cp"].extend(s["stats"] for s in batch)
                if i%self.arch["train"]["report_batch"]==0 or self.interrupted:
                    logger.info(f"Lr: {lr:.3e} | Epoch: [{epoch}][{i}/{len(self.dataset)//3}] | Loss {loss:.4f} "
                                f"({m['loss']/m['scans']:.4f}) | acc {acc:.3f} ({m['acc']/m['scans']:.3f}) | "
                                f"IoU {iou:.3f} ({m['iou']/m['scans']:.3f})")
                    self.checkpoint(epoch,i+1,dict(meters=m,confusion=ev.conf_matrix.cpu(),epoch_seconds=previous_seconds+time.monotonic()-clock))
                    if self.interrupted:
                        atomic_json(self.output/"results.json",dict(status="interrupted",epoch=epoch,next_batch=i+1))
                        return
            self.next_batch,self.partial=0,None
            self.scheduler.step()
            result=self.validate()
            record=dict(epoch=epoch,lr=lr,**result,training_height="A",
                        training_loss=m["loss"]/m["scans"],training_acc=m["acc"]/m["scans"],
                        training_iou=m["iou"]/m["scans"],epoch_seconds=previous_seconds+time.monotonic()-clock)
            train_iou=ev.getIoU()[1].tolist()
            classes={CLASS_NAMES[i]:train_iou[i] for i in range(1,20)}
            record.update(training_class_iou=classes,training_group_scores=group_scores(classes),
                          training_components={k:v/m["scans"] for k,v in m["components"].items()},
                          training_final_acc=float(ev.getacc()),training_final_miou=float(ev.getIoU()[0]),
                          loss_weights=self.weights())
            self.elapsed_seconds+=record["epoch_seconds"]
            self.history.append(record)
            cp=summarize_cp(m["cp"])
            cp.update({f"scans_with_{j}":self.cover.current["scans"][j] for j in range(4)})
            self.epoch_reports.append(dict(current=list(self.cover.rows(self.cover.current)),
                    total=list(self.cover.rows(self.cover.total)),cp=dict(epoch=epoch,**cp)))
            logger.info(f"Validation D epoch {epoch}: loss {result['loss']:.4f} | acc {result['accuracy']:.4f} | "
                        f"mIoU {result['miou']:.6f} | CP9 {record['miou_cp9']:.6f} | small7 {record['miou_small7']:.6f}")
            logger.info(f"19 class IoU: {result['class_iou']}")
            self.checkpoint(epoch)
            if epoch == self.arch["comparison_end_epoch"]:
                atomic_json(self.output/"comparison_epoch30.json", comparison(self.history))
            if self.tb:
                for k in ("miou","accuracy","miou_cp5","miou_cp9","miou_small7"):
                    self.tb.add_scalar("height_on_A/"+k,result["height_on_A"][k],epoch)
                    self.tb.add_scalar("height_off_D/"+k,result[k],epoch)
                for k,tag in (("training_loss","training/loss"),("training_acc","training/acc"),("training_iou","training/mIoU"),
                              ("lr","training/learning_rate"),("miou","validating/mIoU"),("accuracy","validating/acc"),
                              ("loss","validating/loss"),("miou_cp9","validation/mIoU_cp9"),("miou_small7","validation/mIoU_small7")):
                    self.tb.add_scalar(tag,record[k],epoch)
                for name,value in result["class_iou"].items(): self.tb.add_scalar("validation/class_iou/"+name,value,epoch)
                for row in self.epoch_reports[-1]["total"]: self.tb.add_scalar("coverage/"+row["name"],row["coverage_pct"],epoch)
                self.tb.flush()
            atomic_json(self.output/"results.json",dict(status="complete" if epoch+1==epochs else ("comparison_paused" if epoch+1==stop else "running"),
                completed_epoch=epoch,best=best_metrics(self.history)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("smoke", "scratch", "resume"):
        modes.add_argument("--"+mode, action="store_true")
    parser.add_argument("--extend", action="store_true", help="continue after reviewing epoch 30")
    args = parser.parse_args()
    if args.extend and not args.resume:
        parser.error("--extend requires --resume")
    lock = (RUN/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    arch, data, hashes = recipe()
    report = read(RUN/"verification.json")
    if (report["cpu"] != "PASS" or hashes != report["hashes"]
            or arch != yaml.safe_load((RUN/"training_config.yaml").read_text())
            or data != yaml.safe_load((RUN/"dataset_config.yaml").read_text())):
        raise ValueError("Repeat CPU checks before running")
    out = RUN
    if args.smoke:
        out = RUN/"smoke"/str(time.time_ns())
        out.mkdir(parents=True)
    else:
        marker = read(RUN/"smoke_pass.json")
        if marker["hashes"] != hashes or marker["status"] != "PASS":
            raise ValueError("Matching smoke required")
        if args.scratch and (any(RUN.glob("*.path")) or (RUN/"metadata.json").exists()):
            raise FileExistsError("Existing run; do not overwrite")
        if args.resume and not (RUN/"latest.path").is_file():
            raise FileNotFoundError("No E.1h resume checkpoint")
    logger.add(out/"train_log.txt", mode="a")
    with (out/"used_files.txt").open("a") as f:
        f.write(f"PID={os.getpid()} command={sys.executable} {' '.join(sys.argv)} gpu={torch.cuda.get_device_name()}\n")
    t = Trainer(arch,data,out,hashes)
    if args.smoke:
        batch = next(iter(t.loader(0)))
        loss, _, _, info = t.update(batch)
        val = t.validate(smoke=True)
        atomic_json(out/"smoke.json",dict(train_loss=loss,info=info,validation=val))
        atomic_json(RUN/"smoke_pass.json",dict(status="PASS",hashes=hashes,output=str(out)))
        return
    if args.resume:
        t.restore(out/"latest.path")
        t.arm(out/"amp_events.jsonl")
        if args.extend and t.next_epoch < arch["comparison_end_epoch"]+1:
            raise ValueError("Finish epoch 30 before extending")
    else:
        atomic_json(out/"metadata.json",dict(identity=t.identity))
    with SummaryWriter(str(out/"tb_view/events"),purge_step=t.next_epoch if args.resume else None) as t.tb:
        t.train(extend=args.extend)


if __name__ == "__main__":
    main()
