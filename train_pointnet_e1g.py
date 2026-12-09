"""E.1g: scratch E.1f with verified dirty-cell regeneration and earlier auxiliary decay."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import random
import shutil
import signal
import sys
import time

from resume_pointnet_e1f_amp import ResumeTrainer
from train_pointnet_paper_e1f import (
    RUN as PREVIOUS, Trainer as E1f, recipe as previous_recipe, torch, np, yaml, sha256,
    atomic_checkpoint, atomic_json, iouEval, summarize_cp, group_scores, best_metrics, logger, SummaryWriter,
)
from trainer_PointNet_RawCopyPaste_E1 import augmentation, deterministic_encoder, CLASS_NAMES
from lib.utils.partial_regen_e1g import ScanCache, signature, reconstruct

RUN=Path("logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay")
STOP=PREVIOUS/"stop_20261208_epoch44_batch4612"
CONFIG=Path("config/arch/sjnet_pointnet_e1g_partial.yaml")
FILES=[str(CONFIG), "lib/utils/partial_regen_e1g.py", "train_pointnet_e1g.py",
       "verify_pointnet_e1g.py", "resume_pointnet_e1f_amp.py"]


def recipe():
    arch,data,hashes=previous_recipe()
    if arch!=yaml.safe_load((STOP/"training_config.yaml").read_text()) or data!=yaml.safe_load((STOP/"dataset_config.yaml").read_text()):
        raise ValueError("E.1f archived configuration mismatch")
    ref=json.loads((PREVIOUS/"metadata.json").read_text())["identity"]["verified_inputs"]
    if hashes!=ref: raise ValueError("E.1f source or inputs changed")
    for p in (STOP/"source").rglob("*"):
        if p.is_file() and sha256(p)!=sha256(p.relative_to(STOP/"source")):
            raise ValueError("E.1f snapshot differs: "+str(p))
    if sha256("resume_pointnet_e1f_amp.py")!=sha256(STOP/"amp_recovery/19d7f81a97558b41_resume_pointnet_e1f_amp.py"):
        raise ValueError("AMP recovery source differs")
    arch.update(yaml.safe_load(CONFIG.read_text()))
    return arch,data,{**hashes,**{p:sha256(p) for p in FILES}}


class Trainer(ResumeTrainer):
    def __init__(self,arch,data,output,hashes,*,cache_parent):
        super().__init__(arch,data,output,hashes)
        self.identity["mode"]="E.1g"
        self.cache=ScanCache(cache_parent,signature(self.identity["encoder"],data["learning_map"]))
        self.identity["cache_key"]=self.cache.key
        self.scaler=torch.amp.GradScaler("cuda",init_scale=65536.,growth_interval=2_000_000_000)
        self.validation_components=None
        self.arm(output/"amp_events.jsonl")

    def pack(self,epoch,next_batch,partial):
        return dict(super().pack(epoch,next_batch,partial),experiment="E.1g")

    def set_epoch_weights(self,epoch):
        super().set_epoch_weights(epoch)
        d=self.arch["aux_decay"]
        start,end=d["start_epoch"],d["end_epoch"]
        if not 0<=start<end: raise ValueError("Invalid auxiliary decay")
        r=max(0.,min(1.,(end-epoch)/(end-start)))
        self.w_aux2,self.w_aux4,self.w_aux8=d["aux2"]*r,d["aux4"]*r,d["aux8"]

    def weights(self):
        return dict(main_focal=1.,aux2=self.w_aux2,aux4=self.w_aux4,aux8=self.w_aux8,
                    lovasz=self.w_lovasz,boundary=self.w_boundary,paste=self.w_paste)

    def _mix_losses(self,outs,labels,boundary_gt,proj_mask,paste_mask=None):
        assert self.w_paste==0
        logits=outs["logits"].float()
        terms=dict(main_focal=self.criterion_main(logits,labels))
        for name in ("aux2","aux4","aux8"):
            terms[name]=self.criterion_main(outs[name].float(),labels)
        terms["lovasz"]=self.lovasz(torch.softmax(logits,dim=1),labels)
        mask=proj_mask.float().reshape_as(boundary_gt)
        terms["boundary"]=(self.boundary_criterion(outs["boundary"].float(),boundary_gt)*mask).sum()/(mask.sum()+1e-6)
        weights=self.weights()
        loss=terms["main_focal"]
        for k,v in list(terms.items())[1:]:
            loss=loss+weights[k]*v
        vals=dict(zip(terms,torch.stack(list(terms.values())).detach().tolist()))
        vals["fixed_weight_total"]=sum(vals[k]*w for k,w in dict(weights,aux2=.30,aux4=.15).items() if k in vals)
        self.last_components=vals
        if self.validation_components is not None:
            self.validation_components.update({k:v*len(labels) for k,v in vals.items()})
        return loss

    def validate(self):
        self.validation_components=Counter()
        try:
            result=super().validate()
            result["validation_components"]={k:v/result["scans"] for k,v in self.validation_components.items()}
            return result
        finally:
            self.validation_components=None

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
            samples.append(augmentation(r,s["augmentation_seed"]))
        self.prepared=tuple(torch.stack(v).to(self.device) for v in zip(*samples))
        assert self.prepared[0].shape==(len(batch),24,512,512)
        self.forward_rng=(torch.get_rng_state(),torch.cuda.get_rng_state(self.device))
        return self.prepared

    def restore(self,path):
        s=torch.load(path,map_location="cpu",weights_only=False)
        if s["experiment"]!="E.1g" or s["identity"]!=self.identity: raise ValueError("Resume identity mismatch")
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

    def train(self):
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_:setattr(self,"interrupted",True))
        if not self.next_epoch and not self.next_batch:
            atomic_checkpoint(self.output/"epoch0_random_init.path",dict(model=self.model.state_dict(),state_sha256=self.initial_hash,seed=0))
        epochs=self.arch["train"]["max_epochs"]
        for epoch in range(self.next_epoch,epochs):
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
            record=dict(epoch=epoch,lr=lr,**result,**group_scores(result["class_iou"]),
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
            logger.info(f"Validation epoch {epoch}: loss {result['loss']:.4f} | acc {result['accuracy']:.4f} | "
                        f"mIoU {result['miou']:.6f} | CP9 {record['miou_cp9']:.6f} | small7 {record['miou_small7']:.6f}")
            logger.info(f"19 class IoU: {result['class_iou']}")
            self.checkpoint(epoch)
            if self.tb:
                for k,tag in (("training_loss","training/loss"),("training_acc","training/acc"),("training_iou","training/mIoU"),
                              ("lr","training/learning_rate"),("miou","validating/mIoU"),("accuracy","validating/acc"),
                              ("loss","validating/loss"),("miou_cp9","validation/mIoU_cp9"),("miou_small7","validation/mIoU_small7")):
                    self.tb.add_scalar(tag,record[k],epoch)
                for name,value in result["class_iou"].items(): self.tb.add_scalar("validation/class_iou/"+name,value,epoch)
                for row in self.epoch_reports[-1]["total"]: self.tb.add_scalar("coverage/"+row["name"],row["coverage_pct"],epoch)
                self.tb.flush()
            atomic_json(self.output/"results.json",dict(status="complete" if epoch+1==epochs else "running",
                completed_epoch=epoch,best=best_metrics(self.history)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    arch,data,hashes=recipe()
    report=json.loads((RUN/"verification.json").read_text())
    if report["status"]!="PASS" or report["hashes"]!=hashes:
        raise RuntimeError("Missing matching equivalence, benchmark and training preflight")
    if (RUN/"latest.path").exists()!=args.resume or (not args.resume and (RUN/"epoch0_random_init.path").exists()):
        raise ValueError("Scratch/resume mismatch")
    logger.add(RUN/"train_log.txt",mode="a")
    cache_parent=Path(report["cache_parent"])
    if cache_parent.resolve().parent!=(RUN/"cache_generations").resolve():
        raise ValueError("Unexpected E.1g cache location")
    t=Trainer(arch,data,RUN,hashes,cache_parent=cache_parent)
    completed=json.loads((t.cache.root/"complete.json").read_text())
    if completed!=report["cache"] or completed["key"]!=t.cache.key or completed["scans"]!=len(t.dataset):
        raise RuntimeError("Incomplete or mismatched training feature cache")
    if args.resume:
        t.restore(RUN/"latest.path")
        t.arm(RUN/"amp_events.jsonl")
    atomic_json(RUN/"metadata.json",dict(identity=t.identity,base=str(STOP)))
    with (RUN/"used_files.txt").open("a") as f:
        f.write(f"PID={os.getpid()} command={sys.executable} {' '.join(sys.argv)} gpu={torch.cuda.get_device_name()}\n")
    logger.info(f"E.1g PID={os.getpid()} | resume={args.resume} | init={t.initial_hash} | cache={t.cache.key}")
    with SummaryWriter(str(RUN/"tb_view/events"),purge_step=t.next_epoch if args.resume else None) as t.tb:
        t.train()


if __name__=="__main__":
    main()
