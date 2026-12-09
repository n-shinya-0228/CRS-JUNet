"""Resume an existing E.1f checkpoint. Diagnose scaled-gradient overflow before clipping."""
import json
import os
from pathlib import Path
import shutil
import time

from train_pointnet_paper_e1f import (
    RUN, PREFLIGHT, Trainer, recipe, SummaryWriter, atomic_json, best_metrics, sha256, logger, torch,
)


class DiagnosticScaler(torch.amp.GradScaler):
    def scale(self, outputs):
        self.last_loss = outputs.detach()
        return super().scale(outputs)

    def overflow(self, optimizer):
        # The fused unscale kernel records this flag BEFORE clip_grad_norm_ modifies gradients.
        return any(v.item() != 0 for v in self._found_inf_per_device(optimizer).values())


class ResumeTrainer(Trainer):
    def batch_input(self, batch):
        if self.prepared is None:
            self.prepared = super().batch_input(batch)
            self.forward_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(self.device))
        return self.prepared

    def arm(self, diagnostic):
        self.diagnostic = diagnostic
        self.batch_number = self.next_batch
        self.observed_epoch = self.next_epoch
        self.first = True
        # Only dropout consumes RNG in the segmentation forward. Do not replay a
        # model with mutable normalization buffers without also restoring them.
        if any(getattr(m, "track_running_stats", False) for m in self.model.modules()):
            raise RuntimeError("Unexpected mutable normalization statistics")
        state = self.scaler.state_dict()
        self.scaler = DiagnosticScaler("cuda")
        self.scaler.load_state_dict(state)
        self.event("restore", next_epoch=self.next_epoch, next_batch=self.next_batch,
                   loss_scale=state, lr=self.optimizer.param_groups[0]["lr"],
                   cumulative_pastes=sum(self.cover.total["pasted"].values()))

    def event(self, kind, **fields):
        record = dict(event=kind, unix_time=time.time(), pid=os.getpid(), **fields)
        with self.diagnostic.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        logger.info(f"AMP resume | {record}")

    def update(self, batch):
        epoch = batch[0]["epoch"]
        if epoch != self.observed_epoch:
            self.batch_number, self.observed_epoch = 0, epoch
        index = self.batch_number
        self.prepared = None
        retried = False
        try:
            try:
                out = super().update(batch)
            except RuntimeError as exc:
                if str(exc) != "Nonfinite segmentation gradients":
                    raise
                old = self.scaler.state_dict()
                overflow = self.scaler.overflow(self.optimizer)
                original_loss = float(self.scaler.last_loss)
                self.event("gradient_failure", epoch=epoch, batch=index, scans=[s["scan_id"] for s in batch],
                           loss=original_loss, scale=old["scale"], nonfinite_before_clip=overflow)
                if not overflow or old["scale"] <= 1.:
                    raise
                retried = True
            if retried:
                # No optimizer/EMA update or donor tally has occurred. Use a fresh
                # scaler because the old one is already in the UNSCALED state.
                retry_scale = min(65536., max(1., old["scale"]/16.))
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler = DiagnosticScaler("cuda")
                # Persist the new scale in ordinary E.1f checkpoints. No regrowth
                # during the remaining ~420k updates, even with the original CLI.
                self.scaler.load_state_dict(dict(old, scale=retry_scale, _growth_tracker=0,
                                                  growth_interval=2_000_000_000))
                cpu, cuda = self.forward_rng
                torch.set_rng_state(cpu)
                torch.cuda.set_rng_state(cuda, self.device)
                out = super().update(batch)
                self.event("same_batch_recovered", epoch=epoch, batch=index, loss_before=original_loss,
                           loss_after=out[0], scale_before=old["scale"], scale_after=retry_scale,
                           gradient_norm=out[3]["gradient_norm"])
            if self.first or index % 250 == 0:
                self.event("update_ok", epoch=epoch, batch=index, loss=out[0],
                           scale=self.scaler.get_scale(), gradient_norm=out[3]["gradient_norm"])
                self.first = False
            self.batch_number += 1
            return out
        finally:
            self.prepared = self.forward_rng = None


def main():
    arch, data, hashes = recipe()
    gate = json.loads((PREFLIGHT/"verification.json").read_text())
    if gate["status"] != "PASS" or gate["hashes"] != hashes:
        raise RuntimeError("Original recipe identity mismatch")
    logger.add(RUN/"train_log.txt", mode="a")
    model = ResumeTrainer(arch, data, RUN, hashes)
    model.restore(RUN/"latest.path")
    if model.next_epoch >= arch["train"]["max_epochs"]:
        logger.info("This run is already complete")
        return
    root = RUN/"amp_recovery"
    root.mkdir(exist_ok=True)
    copy = root/(sha256(__file__)[:16]+"_"+Path(__file__).name)
    if not copy.exists():
        shutil.copyfile(__file__, copy)
    model.arm(root/"events.jsonl")
    with (RUN/"used_files.txt").open("a") as f:
        f.write(f"resume PID={os.getpid()} command=.venv/bin/python -Bu {Path(__file__).name} "
                f"source={copy} sha256={sha256(copy)}\n")
    with SummaryWriter(str(RUN/"tb_view/events"), purge_step=model.next_epoch) as model.tb:
        atomic_json(RUN/"results.json", dict(status="running",
                    completed_epoch=model.history[-1]["epoch"] if model.history else -1,
                    best=best_metrics(model.history)))
        model.train()


if __name__ == "__main__":
    main()
