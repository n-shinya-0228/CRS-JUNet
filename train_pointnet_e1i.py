"""E.1i: joint regularization experiment on the frozen E.1h recipe."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import random
import signal
import sys
import time

import train_pointnet_e1h as baseline
from train_pointnet_e1h import (
    CLASS_NAMES, SummaryWriter, atomic_checkpoint, atomic_json, best_metrics, comparison,
    group_scores, iouEval, logger, np, read, sha256, summarize_cp, torch, yaml,
)

RUN = Path("logs/SJNet3_PointNet_stepE1i_optimized_regularization")
CONFIG = Path("config/arch/sjnet_pointnet_e1i_optimized.yaml")
FILES = [str(CONFIG), "train_pointnet_e1i.py", "verify_pointnet_e1i.py"]


def recipe():
    arch, data, hashes = baseline.recipe()
    ref = baseline.RUN
    verification = read(ref/"verification.json")
    if (verification["cpu"] != "PASS" or hashes != verification["hashes"]
            or arch != yaml.safe_load((ref/"training_config.yaml").read_text())
            or data != yaml.safe_load((ref/"dataset_config.yaml").read_text())):
        raise ValueError("E.1h inputs changed")
    patch = yaml.safe_load(CONFIG.read_text())
    for key in ("cell_dropout","copy_paste","train"):
        arch[key].update(patch.pop(key))
    arch.update(patch)
    return arch, data, {**hashes, **{p:sha256(p) for p in FILES}}


def check_optimizer(opt, model):
    if (type(opt) is not torch.optim.AdamW or len(opt.param_groups)!=1
            or opt.param_groups[0]["weight_decay"]!=.01
            or list(map(id,opt.param_groups[0]["params"]))!=list(map(id,model.parameters()))):
        raise ValueError("Expected one AdamW group over all segmentation parameters, WD=.01")


def window(rows):
    result = comparison(rows)
    result["at_best"] = {k:{m:rows[v["epoch"]][m] for m in ("epoch","miou","miou_small7","miou_cp9")}
                         for k,v in result["best"].items()}
    return result


class Trainer(baseline.Trainer):
    def __init__(self, arch, data, output, hashes):
        super().__init__(arch,data,output,hashes)
        self.identity["mode"]="E.1i"
        check_optimizer(self.optimizer,self.model)
        logger.info("E.1i init={} AdamW WD={} cache={}",self.initial_hash,
                    self.optimizer.param_groups[0]["weight_decay"],self.cache.key)

    def pack(self, epoch, next_batch, partial):
        return dict(super().pack(epoch,next_batch,partial),experiment="E.1i")

    # The archived E.1h lifecycle hardcodes its checkpoint ID and output names.
    def restore(self,path):
        s=torch.load(path,map_location="cpu",weights_only=False)
        if s["experiment"]!="E.1i" or s["identity"]!=self.identity: raise ValueError("Resume identity mismatch")
        self.model.load_state_dict(s["model_train"]); self.ema_model.load_state_dict(s["model_ema"])
        self.optimizer.load_state_dict(s["optim"]); self.scheduler.load_state_dict(s["scheduler"])
        self.scaler.load_state_dict(s["scaler"]); self.early_stopping.load_state_dict(s["early_stopping"])
        for k in ("next_epoch","next_batch","partial","history","epoch_reports","elapsed_seconds"):
            setattr(self,k,s[k])
        self.cover.restore(s["coverage"]); self.counts=s["cp_counts"]; self.stats_epoch=self.cover.epoch
        py,np_rng,cpu,gpu=s["rng"]
        random.setstate(py); np.random.set_state(np_rng); torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(gpu)
        check_optimizer(self.optimizer,self.model)
        self.set_epoch_weights(self.next_epoch)
        self.export(self.next_batch,self.partial is None)

    def amp_events(self,epoch):
        import json
        with self.diagnostic.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("epoch")==epoch:
                    yield event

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
                loss,pred,labels,update_info=self.update(batch)
                m["gradient_norm"]=update_info["gradient_norm"]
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
            events = Counter(read_event["event"] for read_event in self.amp_events(epoch))
            record.update(amp_scale=self.scaler.get_scale(), gradient_norm_last_batch=m["gradient_norm"],
                          overflow_count=events["gradient_failure"],retry_count=events["same_batch_recovered"],
                          cumulative_pastes=sum(self.cover.total["pasted"].values()))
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
                atomic_json(self.output/"comparison_epoch20.json", window(self.history))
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
    parser.add_argument("--extend", action="store_true", help="continue after reviewing epoch 20")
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
            raise FileNotFoundError("No E.1i resume checkpoint")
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
            raise ValueError("Finish epoch 20 before extending")
    else:
        atomic_json(out/"metadata.json",dict(identity=t.identity))
    with SummaryWriter(str(out/"tb_view/events"),purge_step=t.next_epoch if args.resume else None) as t.tb:
        t.train(extend=args.extend)


if __name__ == "__main__":
    main()
