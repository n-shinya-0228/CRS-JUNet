"""E-PN.1f: unchanged E-PN.1e updates, passive donor observation, epoch checkpoints."""
from collections import Counter, deque
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from trainer_C2_PNOnly_Paper9 import PaperTrainer, CLASSES


class BoundedGradScaler(torch.amp.GradScaler):
    # The original BF16 run doubled 105 times by epoch 21. Preserve backoff and
    # growth *below* the starting scale, without ever feeding a larger scale to backward.
    MAX_SCALE = 65536.

    def load_state_dict(self,state_dict):
        if self.is_enabled():
            scale = state_dict["scale"]
            if not math.isfinite(scale) or scale<=0:
                raise ValueError(f"Invalid saved AMP scale: {scale}")
            state_dict = dict(state_dict,scale=min(scale,self.MAX_SCALE))
        super().load_state_dict(state_dict)

    def update(self,new_scale=None):
        super().update(new_scale)
        if self.is_enabled() and self.get_scale()>self.MAX_SCALE:
            self.load_state_dict(self.state_dict())


def legacy_amp_upgrade(saved,current,epoch):
    """Only allow the recorded pre-fix epoch-21 identity, with two reviewed files changed."""
    fingerprint = hashlib.sha256(json.dumps(saved,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if epoch!=21 or fingerprint!="268c29df6df003c8cddb31a9cd9e10ede24899860260a57fd84634983b5ddc4f":
        return False
    if saved.keys()!=current.keys() or saved["sources"].keys()!=current["sources"].keys():
        return False
    changed = {k for k,h in saved["sources"].items() if h!=current["sources"][k]}
    return (all(saved[k]==current[k] for k in saved if k!="sources")
            and changed=={"lib/trainer/trainer_C2_PNOnly_Paper9_E1f.py",
                          str(Path(__file__).resolve().parents[2]/"train_pointnet_only_rawcp_paper3_9class_e1f.py")})


def atomic(path, writer):
    tmp = path.with_name(path.name+".tmp")
    writer(tmp)
    tmp.replace(path)


def jsonfile(path,data):
    atomic(path,lambda p:p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n"))


def csvfile(path,rows):
    def save(p):
        with p.open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    atomic(path,save)


def rng_state():
    name,keys,pos,gauss,cached = np.random.get_state()
    return dict(python=random.getstate(),numpy=(name,keys.tolist(),pos,gauss,cached),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(r):
    random.setstate(r["python"])
    name,keys,pos,g,cached = r["numpy"]
    np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,g,cached))
    torch.set_rng_state(r["torch"])
    torch.cuda.set_rng_state_all(r["cuda"])


class SelectionView:
    """Observe the existing random index lookup, including duplicate/rejected proposals."""
    def __init__(self,rows,counts):
        self.rows,self.counts = rows,counts

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        self.counts[row["donor_id"]] += 1
        return row


def coverage(size,selected,success,all_selected,all_success):
    return dict(registered=size,selected=selected.total(),unique_selected=len(selected),
                successes=success.total(),unique_success=len(success),coverage_pct=100*len(success)/size,
                never_success_epoch=size-len(success),cum_selected=all_selected.total(),
                cum_unique_selected=len(all_selected),cum_success=all_success.total(),
                cum_unique_success=len(all_success),cum_coverage_pct=100*len(all_success)/size,
                never_success_cumulative=size-len(all_success))


class Trainer(PaperTrainer):
    def __init__(self,*args):
        super().__init__(*args)
        self.root = Path(self.log)
        self.groups = self.donors.groups
        self.selected = {c:Counter() for c in CLASSES}
        self.views = {c:SelectionView(g,self.selected[c]) for c,g in self.groups.items()}
        self.total_selected = {c:Counter() for c in CLASSES}
        self.total_success = {c:Counter() for c in CLASSES}
        self.exhaust = Counter()
        self.history = []
        self.best = {}
        self.stepped = False
        self.optimizer.register_step_post_hook(self._did_step)
        self.scaler = BoundedGradScaler("cuda")
        self.batch_scans = deque(maxlen=self.ARCH["train"]["batch_size"])

    def _did_step(self,*_):
        self.stepped = True

    def _update_ema(self):
        if not self.stepped:
            raise FloatingPointError(f"Optimizer skipped a step (nonfinite gradients): epoch={self.raw.epoch} "
                                     f"batch={self.batch_index} scans={list(self.batch_scans)} "
                                     f"scale_after_backoff={self.scaler.get_scale():g}")
        self.stepped = False
        super()._update_ema()
        self.batch_index += 1

    def prepare(self,s):
        self.batch_scans.append(s["scan_id"])
        self.donors.groups = self.views
        try:
            super().prepare(s)
        finally:
            self.donors.groups = self.groups
        for k in ("search_exhausted","exhausted_objects"):
            self.exhaust[k] += s["stats"].get(k,0)

    @contextmanager
    def scratch_logs(self):
        # Parent hooks write immediately; expose only epochs committed by latest.path.
        with TemporaryDirectory(dir=self.root) as tmp:
            prev,self.log = self.log,tmp
            try:
                yield Path(tmp)
            finally:
                self.log = prev

    def train_epoch(self,train_loader,model,optimizer,epoch,evaluator,color_fn,report=3000,*,limit=None):
        self.batch_index = 0
        self.tic = time.perf_counter()
        self.epoch_lr = optimizer.param_groups[0]["lr"]
        for count in self.selected.values():
            count.clear()
        self.exhaust.clear()
        with self.scratch_logs() as tmp:
            result = super().train_epoch(train_loader,model,optimizer,epoch,evaluator,color_fn,min(report,500),limit=limit)
            used = json.loads((tmp/self.raw_stats.pop("donor_counts_file")).read_text())
        self.train_metrics = dict(zip(("accuracy","miou","loss"),result[:3]))
        self.cover = {}
        for c in CLASSES:
            success,selected = Counter(used[str(c)]),self.selected[c]
            if (success-selected or selected.total()!=self.raw_stats["classes"][str(c)]["attempts"]
                    or success.total()!=self.raw_stats["classes"][str(c)]["objects"]):
                raise ValueError("Donor tracking does not match native CP statistics")
            self.total_selected[c].update(selected)
            self.total_success[c].update(success)
            self.cover[str(c)] = coverage(len(self.groups[c]),selected,success,self.total_selected[c],self.total_success[c])
        # Donor IDs are disjoint across classes (checked by CombinedDonors).
        total = {k:sum(v[k] for v in self.cover.values()) for k in self.cover["2"] if not k.endswith("pct")}
        total.update(coverage_pct=100*total["unique_success"]/total["registered"],
                     cum_coverage_pct=100*total["cum_unique_success"]/total["registered"])
        self.cover["all"] = total
        stats = self.raw_stats
        stats.update(self.exhaust)
        stats["amp_scale_end"] = self.scaler.get_scale()
        stats["three_per_attempt"] = stats["successful_scan_histogram"][3]/max(1,stats["attempted_scans"])
        return result

    def validate(self,*args,**kwargs):
        with self.scratch_logs():
            result = super().validate(*args,**kwargs)
        if not all(math.isfinite(v) for v in (*result,*self.last_class_iou.values())):
            raise FloatingPointError("Nonfinite validation")
        return result

    def _save_checkpoint(self,epoch,best_train_iou,best_val_iou,is_best=False):
        if is_best:
            return  # All selections are published from the same committed epoch below.
        for name,key in (("best_val","miou"),("best_small","small_miou"),("best_cp9","cp9_miou")):
            score = self.last_metrics[key]
            if name not in self.best or score>self.best[name]["score"]:
                self.best[name] = dict(metric=key,score=score,epoch=epoch)
        if epoch!=len(self.history) or self.best["best_val"]["epoch"]!=self.best_val_epoch:
            raise RuntimeError("Epoch or best checkpoint out of sync")
        record = dict(epoch=epoch,lr=self.epoch_lr,next_lr=self.optimizer.param_groups[0]["lr"],
                epoch_seconds=time.perf_counter()-self.tic,train=self.train_metrics,valid=self.last_metrics,
                cp=self.raw_stats,coverage=self.cover)
        self.history.append(json.loads(json.dumps(record,allow_nan=False)))
        state = dict(experiment="E-PN.1f",model_name=self.ARCH["model"]["name"],context_mask=self.context_mask,
                identity=self.identity,arch_cfg=self.ARCH,data_cfg=self.DATA,epoch=epoch,best_val_epoch=self.best_val_epoch,
                best_val_iou=best_val_iou,best_train_iou=best_train_iou,early_stopping=self.early_stopping.state_dict(),
                model=self.model.state_dict(),model_ema=self.ema_model.state_dict(),optim=self.optimizer.state_dict(),
                scheduler=self.scheduler.state_dict(),scaler=self.scaler.state_dict(),rng=rng_state(),
                best=self.best,history=self.history,selected={c:dict(v) for c,v in self.total_selected.items()},
                successes={c:dict(v) for c,v in self.total_success.items()})
        atomic(self.root/"latest.path",lambda p:torch.save(state,p))
        self.publish(state)
        def scalars(prefix,data):
            for k,v in data.items():
                if isinstance(v,dict):
                    scalars(f"{prefix}/{k}",v)
                elif isinstance(v,(int,float)):
                    self.writer.add_scalar(f"{prefix}/{k}",v,epoch)
        scalars("paper_cp",self.raw_stats)
        scalars("donor_coverage",self.cover)
        self.writer.add_scalar("epoch/seconds",self.history[-1]["epoch_seconds"],epoch)
        self.writer.flush()

    def publish(self,state):
        # Idempotent after a crash between committing latest and exporting the views.
        for name,sel in self.best.items():
            if sel["epoch"]==state["epoch"]:
                best = dict(state,selection=sel,model=state["model_ema"],model_train=state["model"])
                atomic(self.root/(name+".path"),lambda p:torch.save(best,p))
        jsonfile(self.root/"training_history.json",self.history)
        rows = [dict(epoch=r["epoch"],group=c,**v) for r in self.history for c,v in r["coverage"].items()]
        csvfile(self.root/"donor_coverage.csv",rows)
        for name,key in (("validation_metrics","valid"),("cp_stats","cp"),("donor_coverage","coverage")):
            lines = [dict(epoch=r["epoch"],**{"groups":r[key]}) if key=="coverage" else r[key] for r in self.history]
            atomic(self.root/(name+".jsonl"),lambda p:p.write_text("".join(json.dumps(v,allow_nan=False)+"\n" for v in lines)))
        csvfile(self.root/"donor_usage_counts.csv",[
            dict(learning_id=c,donor_id=d["donor_id"],selected=self.total_selected[c][d["donor_id"]],
                 successful=self.total_success[c][d["donor_id"]]) for c in CLASSES for d in self.groups[c]])
        from report_pnonly_e1f import coverage_plot
        coverage_plot(self.root,self.history)

    def resume_latest(self):
        s = torch.load(self.root/"latest.path",map_location="cpu",weights_only=True,mmap=True)
        migrate = legacy_amp_upgrade(s["identity"],self.identity,s["epoch"])
        if (s["experiment"]!="E-PN.1f" or (s["identity"]!=self.identity and not migrate) or s["arch_cfg"]!=self.ARCH
                or s["data_cfg"]!=self.DATA or "model_train" in s):
            raise ValueError("Expected matching E-PN.1f latest, not inference or legacy weights")
        self.model.load_state_dict(s["model"])
        self.ema_model.load_state_dict(s["model_ema"])
        self.optimizer.load_state_dict(s["optim"])
        self.scheduler.load_state_dict(s["scheduler"])
        self.scaler.load_state_dict(s["scaler"])
        if migrate:
            record = dict(epoch=s["epoch"],old_scaler=s["scaler"],restored_scaler=self.scaler.state_dict(),
                          reason="Bound BF16 loss scaling; retain fail-stop on any nonfinite gradient",
                          old_identity=s["identity"],new_identity=self.identity)
            jsonfile(self.root/"epoch22_amp_recovery.json",record)
            self.logger.info("AMP recovery: saved scale {} -> {}; optimizer and LR scheduler restored",
                             s["scaler"]["scale"],self.scaler.get_scale())
        self.early_stopping.load_state_dict(s["early_stopping"])
        self.best_train_iou,self.best_val_iou,self.best_val_epoch = s["best_train_iou"],s["best_val_iou"],s["best_val_epoch"]
        self.start_epoch,self.history,self.best = s["epoch"]+1,s["history"],s["best"]
        for c in CLASSES:
            self.total_selected[c] = Counter(s["selected"][c])
            self.total_success[c] = Counter(s["successes"][c])
            self.cumulative[c] = set(self.total_success[c])
        self.publish(s)
        restore_rng(s["rng"])
