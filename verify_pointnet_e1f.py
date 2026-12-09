"""Verify the observation path against E.1e on real, identically seeded GPU batches."""
import copy
import gc
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from train_pointnet_paper_e1f import (BASE, PREFLIGHT, E1e, Trainer, atomic_json, recipe, sha256,
                                      torch, np, yaml, summary)
from trainer_PointNet_RawCopyPaste_E1 import build_scheduler, state_digest
from trainer_PointNet_SharedSoftAlpha_D5 import nested_digest
from lib.utils.donor_coverage_e1f import Coverage


def schedule_check(train):
    p=torch.nn.Parameter(torch.zeros(()));o=torch.optim.AdamW([p],lr=train["lr"])
    sch=build_scheduler(o,train);rates=[o.param_groups[0]["lr"]]
    for _ in range(100):
        o.step();sch.step();rates.append(o.param_groups[0]["lr"])
    assert np.allclose(rates[:6],np.linspace(.0001,.001,6),rtol=0,atol=1e-14)
    assert np.allclose(rates[5:],1e-5+(.001-1e-5)*(1+np.cos(np.arange(96)*np.pi/95))/2,rtol=0,atol=1e-14)
    return rates


def main():
    PREFLIGHT.mkdir(exist_ok=True,parents=True)
    if (PREFLIGHT/"verification.json").is_file():raise FileExistsError("Preflight already passed")
    for suite in ("test_pointnet_e1f","test_pointnet_e1e","test_pointnet_training_e1"):
        with (PREFLIGHT/(suite+".log")).open("w") as log:
            subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-p",suite+".py","-v"],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    arch,data,hashes=recipe()
    rates=schedule_check(arch["train"])
    junior=json.loads(Path("hirobe/SphericalBEVFusion_NoCopyPaste_bs2_1127/results.json").read_text())
    assert junior["epochs_completed"]==100
    gpu_procs=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if gpu_procs: raise RuntimeError("GPU in use before preflight: "+gpu_procs)
    resources=dict(gpu=torch.cuda.get_device_name(),free_total_gpu_bytes=torch.cuda.mem_get_info(),
                   disk_free_bytes=shutil.disk_usage(".").free,junior_epochs=junior["epochs_completed"])
    t=Trainer(arch,data,PREFLIGHT,hashes)
    ref=json.loads((BASE/"metadata.json").read_text())["identity"]
    assert t.initial_hash==ref["initial_state_sha256"] and t.encoder_state_hash==state_digest(t.encoder.state_dict())
    assert not t.early_stopping.enabled and not t.early_stopping.should_stop(99)
    assert not t.validation.is_train and t.validation.copy_paste_prob==0 and not t.ema_model.training
    assert Trainer.validate is E1e.validate and Trainer._mix_losses is E1e._mix_losses
    assert len([m for m in t.model.modules() if isinstance(m,torch.nn.Dropout2d) and m.p==.3])==12
    for c,group in t.donors.groups.items():
        root=t.donors.legacy.root if c in t.donors.legacy.groups else t.donors.root
        for row in group:
            assert sha256(root/row["file"])==row["sha256"],row["donor_id"]
    donor_counts={c:len(v) for c,v in t.cover.ids.items()}
    assert donor_counts=={int(k):v for k,v in json.loads((BASE/"verified_preflight.json").read_text())["source_audit"]["groups"].items()}
    print("DB/recipe/schedule PASS",donor_counts,resources,flush=True)
    # Consume batches from all four real workers. Use the exact same raw rows in both arms.
    check=Coverage(t.donors.groups);workers=set();seen=set();sizes=Counter();chosen=None
    sr=Counter();pr=Counter()
    loader=iter(t.loader(0))
    for step,batch in enumerate(loader):
        for raw in batch:
            assert raw["index"] not in seen
            seen.add(raw["index"]);workers.add(raw["reader_worker"])
            a,b=copy.deepcopy(raw),copy.deepcopy(raw)
            E1e.prepare(t,a);t.prepare(b)
            assert a["placement"]==b["placement"]
            for key in ("points","packed","paste_points"):np.testing.assert_array_equal(a[key],b[key])
            assert a["stats"]==b["stats"]
            selected,pasted=b["donor_events"]
            sr.update(selected);pr.update(p["donor_id"] for p in a["placement"] or [])
            check.add(0,selected,pasted,b["stats"])
            sizes[len(pasted)]+=1
            if len(pasted)==3 and chosen is None:chosen=copy.deepcopy(batch)
        if len(workers)==4 and chosen and (sr.keys()-pr.keys()) and sizes[0]:break
        if step>=15:raise AssertionError("Did not exercise four workers / triple / failure")
    del loader
    assert check.total["pasted"]==pr and check.total["selected"]==sr and max(sizes)<=3
    assert all(0<=r["coverage_pct"]<=100 for r in check.rows(check.total))
    assert sum(r["unique_pasted"] for r in check.rows(check.total))==len(pr)
    print("Paired proposals PASS",len(seen),"workers",workers,"success histogram",sizes,flush=True)
    # E.1e data path (no observer) and reference loss at the same model/RNG state.
    with patch.object(t,"prepare",E1e.prepare.__get__(t)):
        x,y,paste=t.batch_input(copy.deepcopy(chosen))
    t.model.train()
    with torch.random.fork_rng(devices=[0]),torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
        ref_loss=float(t._mix_losses(t.model(x),y,t.boundary(y,x[:,23:24]),x[:,23:24],paste))
    real_input=t.batch_input
    def compare_input(batch):
        actual=real_input(batch)
        for lhs,rhs in zip(actual,(x,y,paste)):torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
        return actual
    with patch.object(t,"batch_input",compare_input):
        loss,_,_,diag=t.update(chosen)
    assert abs(loss-ref_loss)<1e-6 and diag["input_shape"]==[3,24,512,512] and diag["gradient_norm"]>0
    assert t.encoder_state_hash==state_digest(t.encoder.state_dict()) and not t.encoder.training
    assert all(not p.requires_grad and p.grad is None for p in t.encoder.parameters())
    assert all(int(v["step"])==1 for v in t.optimizer.state.values())
    def state(obj):
        return (state_digest(obj.model.state_dict()),state_digest(obj.ema_model.state_dict()),
                nested_digest(obj.optimizer.state_dict()),obj.scheduler.state_dict(),obj.scaler.state_dict(),
                copy.deepcopy(obj.cover.state()),obj.counts.copy())
    before=state(t)
    assert t.initial_hash not in before[:2]
    # The smoke checkpoint is never used to initialize the formal run.
    partial=dict(meters=dict(scans=3,cp=[r["stats"] for r in chosen]),epoch_seconds=1.)
    t.checkpoint(0,1,partial)
    rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
    del t,real_input,x,y,paste;gc.collect();torch.cuda.empty_cache()
    resumed=Trainer(arch,data,PREFLIGHT,hashes);resumed.restore(PREFLIGHT/"latest.path")
    assert state(resumed)==before and (resumed.next_epoch,resumed.next_batch)==(0,1)
    assert torch.equal(rng[0],torch.get_rng_state()) and torch.equal(rng[1],torch.cuda.get_rng_state())
    loss2,*_=resumed.update(next(iter(resumed.loader(0,resumed.next_batch))))
    assert np.isfinite(loss2) and sum(resumed.cover.total["scans"].values())==6
    atomic_json(PREFLIGHT/"verification.json",dict(status="PASS",hashes=hashes,donors=donor_counts,
            resources=resources,reader_workers=sorted(workers),paired_scans=len(seen),pasted_hist=dict(sizes),
            selected_only_unique=len(sr.keys()-pr.keys()),all_inputs_bitwise_equal=True,
            smoke_loss=loss,e1e_reference_loss=ref_loss,gradient_norm=diag["gradient_norm"],resumed_loss=loss2,
            initial_sha256=resumed.initial_hash,frozen_encoder=resumed.encoder_state_hash,lr_at_epoch_boundaries=rates))
    print("PASS loss",loss,"reference",ref_loss,"resumed",loss2,flush=True)


if __name__=="__main__":
    main()
