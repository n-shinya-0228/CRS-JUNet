"""E.1j: E.1i with the Raw CP scan probability restored to 0.50."""
import argparse
import fcntl
import os
from pathlib import Path
import random
import sys
import time

import train_pointnet_e1i as prior
from train_pointnet_e1i import (
    SummaryWriter, atomic_json, check_optimizer, logger, np, read, sha256, torch, yaml,
)

RUN = Path("logs/SJNet3_PointNet_stepE1j_cp_restore")
CONFIG = Path("config/arch/sjnet_pointnet_e1j_cp_restore.yaml")
FILES = [str(CONFIG), "train_pointnet_e1j.py", "verify_pointnet_e1j.py"]


def recipe():
    arch, data, hashes = prior.recipe()
    ref = prior.RUN
    report = read(ref/"verification.json")
    if (report["cpu"] != "PASS" or hashes != report["hashes"]
            or arch != yaml.safe_load((ref/"training_config.yaml").read_text())
            or data != yaml.safe_load((ref/"dataset_config.yaml").read_text())):
        raise ValueError("E.1i inputs changed")
    patch = yaml.safe_load(CONFIG.read_text())
    if patch != {"copy_paste":{"probability":.5}} or arch["copy_paste"]["probability"] != .25:
        raise ValueError("Expected only the E.1i CP probability override")
    arch["copy_paste"].update(patch["copy_paste"])
    return arch, data, {**hashes, **{p:sha256(p) for p in FILES}}


class Trainer(prior.Trainer):
    # Use the same initializer without the hard-coded E.1i identifier.
    def __init__(self, arch, data, output, hashes):
        prior.baseline.Trainer.__init__(self,arch,data,output,hashes)
        self.identity["mode"]="E.1j"
        check_optimizer(self.optimizer,self.model)
        logger.info("E.1j init={} AdamW WD={} cache={}",self.initial_hash,
                    self.optimizer.param_groups[0]["weight_decay"],self.cache.key)

    def pack(self, epoch, next_batch, partial):
        return dict(super().pack(epoch,next_batch,partial),experiment="E.1j")

    # Keep the parent restore order, but reject other runs before loading weights.
    def restore(self,path):
        s=torch.load(path,map_location="cpu",weights_only=False)
        if s["experiment"]!="E.1j" or s["identity"]!=self.identity: raise ValueError("Resume identity mismatch")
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
            raise FileNotFoundError("No E.1j resume checkpoint")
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
