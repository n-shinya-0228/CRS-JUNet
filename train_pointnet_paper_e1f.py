"""E.1f: scratch training with passive donor coverage on the verified E.1e pipeline."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

from train_pointnet_paper_e1e import (
    Trainer as E1e, RUN as BASE, SummaryWriter, augment, deterministic_encoder, logger,
    sha256, atomic_json, torch, yaml, summary,
)
import numpy as np
from trainer_PointNet_RawCopyPaste_E1 import atomic_checkpoint, iouEval, summarize_cp
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import raw_collate
from lib.utils.donor_coverage_e1f import Coverage, ObservedDatabase, NAMES, SMALL, write_csv

RUN = Path("logs/SJNet3_PointNet_stepE1f_raw_cp_100epochs_coverage")
PREFLIGHT = RUN.with_name(RUN.name+"_preflight")
CFG = Path("config/arch/sjnet_pointnet_e1f_coverage.yaml")
FILES = [str(CFG),"train_pointnet_paper_e1f.py","verify_pointnet_e1f.py","tests/test_pointnet_e1f.py",
         "lib/utils/donor_coverage_e1f.py","lib/models/SJNet3_PointNet.py","lib/models/SJNet3_PointNet_Gated.py",
         "lib/dataset/Parser_PointNet.py","lib/dataset/SemanticKitti_PointNet.py",
         "lib/utils/ioueval.py","evaluate_pointnet_fixed_alpha_sensitivity.py",
         "lib/losses/__init__.py","lib/losses/Lovasz_Softmax.py",
         "lib/models/SJNet3_PointNet_Gated_Local3_ClassAlpha.py","lib/utils/pointnet_copy_paste_e0.py"]
BEST = {"miou":"best_val.path","miou_cp9":"best_cp9.path","miou_small7":"best_small7.path"}


def recipe():
    ref=json.loads((BASE/"metadata.json").read_text())["identity"]
    for p,h in ref["code"].items():
        if sha256(BASE/"source"/p)!=h or sha256(p)!=h:
            raise ValueError("E.1e source mismatch: "+p)
    for p,h in ref["verified_inputs"].items():
        if sha256(p)!=h: raise ValueError("E.1e input mismatch: "+p)
    arch=yaml.safe_load((BASE/"training_config.yaml").read_text())
    data=yaml.safe_load((BASE/"dataset_config.yaml").read_text())
    if json.loads(json.dumps([arch,data])) != [ref["arch"],ref["data"]]:
        raise ValueError("Archived configs differ from run identity")
    overlay=yaml.safe_load(CFG.read_text())
    if Path(overlay["base_run"])!=BASE: raise ValueError("Wrong base run")
    train=dict(overlay["train"])
    arch["train"]["early_stopping"].update(train.pop("early_stopping"))
    arch["train"].update(train)
    hashes={**ref["code"],**ref["verified_inputs"],**{p:sha256(p) for p in FILES}}
    return arch,data,hashes


def tagged_collate(batch):
    worker=torch.utils.data.get_worker_info()
    for s in batch:
        s["reader_worker"]=worker.id if worker else -1
    return raw_collate(batch)


def group_scores(iou):
    return {key:sum(iou[NAMES[c]] for c in ids)/len(ids)
            for key,ids in (("miou_cp9",NAMES),("miou_small7",SMALL))}


def best_metrics(history):
    result={}
    for k in BEST:
        row=max(history,key=lambda r:r[k],default=None)
        result[k]=dict(score=row[k],epoch=row["epoch"]) if row else dict(score=-1.,epoch=None)
    return result


class Trainer(E1e):
    def __init__(self,arch,data,output,hashes):
        super().__init__(arch,data,output)
        self.identity.update(mode="E.1f",verified_inputs=hashes)
        self.cover=Coverage(self.donors.groups)
        self.epoch_reports=[]
        assert not self.early_stopping.enabled

    def loader(self,epoch,start_batch=0):
        loader=super().loader(epoch,start_batch)
        loader.collate_fn=tagged_collate
        return loader

    def prepare(self,sample):
        selected=[]
        if self.enabled:
            with deterministic_encoder():
                augment(sample,ObservedDatabase(self.donors,selected),self.data["learning_map"],
                        self.arch["copy_paste"],self.device)
        sample["donor_events"]=(selected,[p["donor_id"] for p in sample["placement"] or []])

    def update(self,batch):
        result=super().update(batch)
        for s in batch:
            self.cover.add(s["epoch"],*s["donor_events"],s["stats"])
        return result

    def pack(self,epoch,next_batch,partial):
        return dict(experiment="E.1f",identity=self.identity,arch_cfg=self.arch,data_cfg=self.data,epoch=epoch,
                    next_epoch=epoch if partial is not None else epoch+1,next_batch=next_batch,partial=partial,
                    model_train=self.model.state_dict(),model_ema=self.ema_model.state_dict(),
                    optim=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),scaler=self.scaler.state_dict(),
                    history=self.history,epoch_reports=self.epoch_reports,coverage=self.cover.state(),cp_counts=self.counts,
                    elapsed_seconds=self.elapsed_seconds,early_stopping=self.early_stopping.state_dict(),
                    best=best_metrics(self.history),
                    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()))

    def checkpoint(self,epoch,next_batch=0,partial=None):
        state=self.pack(epoch,next_batch,partial)
        if partial is None:
            for key,file in BEST.items():
                if state["best"][key]["epoch"]==epoch:
                    atomic_checkpoint(self.output/file,dict(state,model=state["model_ema"],selection=key))
                    logger.info(f"Best {key}={state['best'][key]['score']:.6f}: {file} (epoch {epoch})")
        atomic_checkpoint(self.output/"latest.path",dict(state,model=state["model_train"]))
        self.export(next_batch,partial is None)
        logger.info(f"Saved latest.path: epoch={epoch} next_batch={next_batch}")

    def restore(self,path):
        s=torch.load(path,map_location="cpu",weights_only=False)
        if s["experiment"]!="E.1f" or s["identity"]!=self.identity: raise ValueError("Resume identity mismatch")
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

    def export(self,next_batch,complete):
        epoch=self.cover.epoch
        rows=list(self.cover.rows(self.cover.current)); totals=list(self.cover.rows(self.cover.total))
        atomic_json(self.output/"coverage_progress.json",dict(epoch=epoch,next_batch=next_batch,complete=complete,
                    by_epoch=rows,cumulative=totals))
        write_csv(self.output/"donor_usage_counts.csv",self.cover.usage())
        if complete:
            folder=self.output/"donor_usage_by_epoch";folder.mkdir(exist_ok=True)
            write_csv(folder/f"epoch_{epoch:03}.csv",self.cover.usage())
        if self.history:
            atomic_json(self.output/"training_history.json",self.history)
            write_csv(self.output/"class_iou_history.csv",(dict(epoch=r["epoch"],**r["class_iou"]) for r in self.history))
            write_csv(self.output/"copy_paste_statistics.csv",(r["cp"] for r in self.epoch_reports))
            for name,k in (("by_epoch","current"),("cumulative","total")):
                write_csv(self.output/f"donor_coverage_{name}.csv",(v for r in self.epoch_reports for v in r[k]))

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
            m=dict(scans=0,loss=0.,acc=0.,iou=0.,cp=[])
            previous_seconds=0.
            if self.partial:
                m=self.partial["meters"];ev.conf_matrix.copy_(self.partial["confusion"])
                previous_seconds=self.partial["epoch_seconds"]
            for i,batch in enumerate(self.loader(epoch,self.next_batch),self.next_batch):
                loss,pred,labels,_=self.update(batch)
                ev.addBatch(pred,labels);acc=float(ev.getacc());iou=float(ev.getIoU()[0])
                n=len(batch);m["scans"]+=n
                for k,v in (("loss",loss),("acc",acc),("iou",iou)): m[k]+=v*n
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--resume",action="store_true");args=parser.parse_args()
    arch,data,hashes=recipe()
    gate=json.loads((PREFLIGHT/"verification.json").read_text())
    if gate["status"]!="PASS" or gate["hashes"]!=hashes: raise ValueError("Run E.1f preflight")
    if args.resume and not (RUN/"latest.path").is_file(): raise FileNotFoundError("Missing E.1f latest.path")
    RUN.mkdir(parents=True,exist_ok=args.resume)
    logger.add(RUN/"train_log.txt",mode="a")
    t=Trainer(arch,data,RUN,hashes)
    if args.resume:
        t.restore(RUN/"latest.path")
    else:
        for p in hashes:
            if Path(p).suffix not in (".py",".yaml"): continue
            dest=RUN/"source"/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        (RUN/"training_config.yaml").write_text(yaml.safe_dump(arch,sort_keys=False))
        shutil.copyfile(BASE/"dataset_config.yaml",RUN/"dataset_config.yaml")
        shutil.copyfile(PREFLIGHT/"verification.json",RUN/"verified_preflight.json")
        atomic_json(RUN/"metadata.json",dict(identity=t.identity,scratch=True,base=str(BASE)))
        atomic_json(RUN/"training_history.json",[])
        atomic_json(RUN/"results.json",dict(status="running",completed_epoch=-1))
    with (RUN/"used_files.txt").open("a") as f:
        f.write(f"PID={os.getpid()} command={sys.executable} {' '.join(sys.argv)} cwd={Path.cwd()}\n"
                f"base={BASE} base command=.venv/bin/python -Bu train_pointnet_paper_e1e.py\n"
                f"git={subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()} gpu={torch.cuda.get_device_name()}\n"
                f"donors={dict((k,len(v)) for k,v in t.cover.ids.items())}\n"
                "Source hashes and frozen encoder: metadata.json. Source copies: source/.\n")
    logger.info(f"E.1f PID={os.getpid()} | resume={args.resume} | init={t.initial_hash}")
    with SummaryWriter(str(RUN/"tb_view/events"),purge_step=t.next_epoch if args.resume else None) as t.tb:
        t.train()


if __name__=="__main__":
    main()
