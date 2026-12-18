"""Read-only CPU checks of archived inputs; writes only E.1h preparation artifacts."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import math
import shutil
import subprocess
from pathlib import Path
import json
from unittest.mock import Mock
import train_pointnet_e1h as h
from train_pointnet_e1h import RUN, BASE, g, torch, read, yaml, atomic_json, sha256
from trainer_PointNet_RawCopyPaste_E1 import (
    SJNet3_PointNet_Gated_Local3, state_digest, validation_dataset, build_scheduler,
    class_weights, bev_collate_fn,
)
from evaluate_pointnet_fixed_alpha_sensitivity import dataset_manifest
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti
from lib.utils.raw_point_copy_paste_e1e import CombinedDonors


def diff(old,new,prefix=""):
    changes = {}
    for k in sorted(old.keys() | new.keys()):
        a,b = old.get(k),new.get(k)
        if isinstance(a,dict) and isinstance(b,dict):
            changes.update(diff(a,b,prefix+str(k)+"."))
        elif a!=b:
            changes[prefix+str(k)] = {"before":a,"E.1h":b}
    return changes


def cache_test(arch,data,identity,hashes):
    verified = read(g.RUN/"verification.json")
    spec = read(Path(verified["cache_spec"]))
    # Verify archived device metadata without starting a CUDA context.
    assert spec["gpu"] == "NVIDIA GeForce RTX 5060 Ti" and spec["torch"] == str(torch.__version__)
    assert spec["encoder"] == hashes[arch["dataset"]["pointnet"]["encoder"]]
    assert spec["mapping"] == [list(x) for x in sorted(data["learning_map"].items())]
    assert spec["grid"] == [512,512,51.2]
    by_file = {Path(p).name:v for p,v in hashes.items()}
    assert all(by_file[k]==v for k,v in spec["code"].items())
    parent = h.cache_location(spec,19130)
    root = parent/verified["cache"]["key"]
    ds = SemanticKitti("SemanticKitti",data,arch["copy_paste"],False)
    db = CombinedDonors(ds.database,arch["copy_paste"]["new_database"])
    donors = {k:len(v) for k,v in db.groups.items()}
    assert set(donors)=={2,3,4,5,6,7,8,18,19} and min(donors.values())>0
    size = 0
    checked = {}
    cache = g.ScanCache(parent,spec)
    for i,(scan,pair) in enumerate(zip(ds.files,identity["raw_train_manifest"],strict=True)):
        assert str(scan.resolve())==pair[0]["path"]
        for file in pair:
            stat = Path(file["path"]).stat()
            assert (stat.st_size,stat.st_mtime_ns)==(file["size"],file["mtime_ns"])
        seq = scan.parent.parent.name
        size += (root/seq/(scan.stem+".npz")).stat().st_size
        if seq not in checked:
            s = ds[i]
            base = cache.get(s["scan_id"],s["points"],s["packed"],None,data["learning_map"])
            assert base["values"].shape==(23,len(base["cells"]))
            checked[seq] = s["scan_id"]
    assert size==verified["cache"]["bytes"] and len(checked)==10
    val = validation_dataset("SemanticKitti",data,arch)
    assert dataset_manifest(val,"SemanticKitti")[2]==identity["validation_manifest_sha256"]
    batch = bev_collate_fn([val[i] for i in range(3)])
    x = torch.cat((batch[0],batch[1].float()),1)
    assert x.shape==(3,24,512,512) and torch.isfinite(x).all() and not batch[14].count_nonzero()
    sample = dict(hybrid24=x[0],label=batch[2][0],paste_mask=batch[14][0])
    for seed in range(4):
        old = h.augmentation(sample,seed)
        new = h.augment_input(sample,seed,arch["cell_dropout"])
        assert all(torch.equal(a,b) for a,b in zip(old,new))
    return dict(key=cache.key,bytes=size,records=len(ds),raw_digest_crc_samples=checked,
                validation=len(val),input_shape=list(x.shape),donors=donors,
                prior_equivalence_cases=len(verified["equivalence"]),prior_amp_smoke=verified["smoke"])


def schedule(arch):
    trainer = object.__new__(h.Trainer)
    trainer.arch = arch
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=.002,weight_decay=.005)
    sched = build_scheduler(opt,arch["train"])
    old = read(BASE/"training_history.json")
    trace = {}
    for epoch in range(71):
        lr = opt.param_groups[0]["lr"]
        expected = .002*(.1+.9*epoch/5) if epoch<5 else .00001+.00199*(1+math.cos(math.pi*(epoch-5)/65))/2
        assert abs(lr-expected)<1e-12
        if epoch<len(old):
            assert old[epoch]["epoch"]==epoch and abs(lr-old[epoch]["lr"])<1e-12
        trainer.set_epoch_weights(epoch)
        ratio = max(0,min(1,(60-epoch)/10))
        assert trainer.weights()==dict(main_focal=1,aux2=.3*ratio,aux4=.15*ratio,aux8=.1,
                                       lovasz=.5,boundary=.2,paste=0)
        trace[epoch] = dict(lr=lr,weights=trainer.weights())
        if epoch==31:
            other = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=.002)
            restored = build_scheduler(other,arch["train"])
            other.load_state_dict(opt.state_dict())
            restored.load_state_dict(sched.state_dict())
            opt,sched = other,restored
        opt.step()
        sched.step()
    return trace


def validation_test():
    t = object.__new__(h.Trainer)
    t.device = torch.device("cpu")
    x = torch.zeros(3,24,1,4)
    x[:,0,0,:2] = -.5
    x[:,23] = 1
    labels = torch.tensor([7,8,2,3]).view(1,1,4).expand(3,1,4)
    logits = torch.zeros(3,20,1,4).scatter_(1,labels.unsqueeze(1),1.)
    saved = logits.clone()
    t.ema_model = Mock(return_value={"logits":logits})
    t.val_loader = lambda: [(x[:,:23],x[:,23:],labels)]
    t.boundary = lambda *_: None
    t._mix_losses = lambda *_: torch.tensor(1.)
    rec = t.validate(smoke=True)
    t.ema_model.eval.assert_called_once()
    t.ema_model.assert_called_once()
    assert torch.equal(logits,saved)
    assert abs(rec["accuracy"]-1)<1e-12 and abs(rec["height_on_A"]["accuracy"]-.5)<1e-12
    for key,n in [("miou",19),("miou_cp5",5),("miou_cp9",9),("miou_small7",7)]:
        assert abs(rec[key]-(2 if n==5 else 4)/n)<1e-12
    keys = ["miou","miou_small7","miou_cp9"]
    history = [dict(epoch=i,height_on_A={k:float(i==3) for k in keys},
                    **{k:float(i==j) for j,k in enumerate(keys)}) for i in range(4)]
    assert [h.best_metrics(history)[k]["epoch"] for k in keys]==[0,1,2]
    return rec


def main():
    if not __debug__ or any(RUN.glob("*.path")) or (RUN/"metadata.json").exists():
        raise RuntimeError("Preparation only, before training, assertions required")
    torch.set_num_threads(3)
    arch,data,hashes = h.recipe()
    identity = read(g.RUN/"metadata.json")["identity"]
    original = read(BASE/"metadata.json")["identity"]
    train = arch["train"]
    assert (train["lr"],train["wup_epochs"],train["cos_epochs"],train["max_epochs"],train["min_lr"],
            train["w_decay"],train["batch_size"],train["seed"],train["gradient_clip"],train["ema_decay"]) == (
            .002,5,65,70,.00001,.005,3,0,5,.99)
    assert not train["early_stopping"]["enabled"] and arch["comparison_end_epoch"]==30
    assert arch["cell_dropout"]=={"rate":.1,"probability":.5} and arch["model"]["dropout"]==.3
    cp = arch["copy_paste"]
    assert cp["enabled"] and cp["probability"]==.5 and cp["search_budget"]==24 and cp["max_objects_per_scan"]==3
    assert cp["pointnet_encoder_frozen"] and data["split"]["valid"]==[8]
    assert [i for i,v in data["learning_ignore"].items() if v]==[0]
    changes = {}
    for ref,folder in [("e1e",BASE),("e1g",g.RUN)]:
        old = yaml.safe_load((folder/"training_config.yaml").read_text())
        changes[ref] = diff(old,arch)
        assert old["copy_paste"]==cp
        assert old["model"]==arch["model"] and old["dataset"]==arch["dataset"]
        assert yaml.safe_load((folder/"dataset_config.yaml").read_text())==data
        for p,sha in hashes.items():
            archived = folder/"source"/p
            if archived.exists():
                assert sha256(archived)==sha,p
    assert set(changes["e1e"])=={"train.early_stopping.enabled","aux_decay","cell_dropout",
                                "comparison_end_epoch","validation_standard"}
    assert set(changes["e1g"])=={"train.lr","train.max_epochs","train.cos_epochs","aux_decay.start_epoch",
                                "aux_decay.end_epoch","cell_dropout","comparison_end_epoch","validation_standard"}
    torch.manual_seed(0)
    model = SJNet3_PointNet_Gated_Local3(in_channels=24,nclasses=20,drop=.3)
    init = state_digest(model.state_dict())
    assert init==identity["initial_state_sha256"]==original["initial_state_sha256"]
    drops = [m.p for m in model.modules() if isinstance(m,torch.nn.Dropout2d)]
    assert drops==[.3]*12
    print("PASS config, archived inputs, seed 0 scratch, Dropout2d",init)
    trace = schedule(arch)
    print("PASS scheduler, resume boundary and loss weights 0..70")
    rec = validation_test()
    print("PASS single forward, independent D/A, groups and OFF checkpoint selection")
    cache = cache_test(arch,data,identity,hashes)
    print("PASS train/validation manifests, cache, donors, 24ch and legacy augmentation")
    assert not torch.cuda.is_initialized()
    RUN.mkdir(exist_ok=True)
    for ref,delta in changes.items():
        atomic_json(RUN/f"config_diff_{ref}.json",delta)
    for name,cfg in [("training",arch),("dataset",data)]:
        (RUN/f"{name}_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    for p in hashes:
        if Path(p).suffix in (".py",".yaml"):
            dst = RUN/"source"/p
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dst)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    (RUN/"used_files.txt").write_text("HEAD="+commit+"\n"+ "".join(f"{v}  {k}\n" for k,v in hashes.items()))
    atomic_json(RUN/"verification.json",dict(cpu="PASS",gpu_smoke="not run at preparation",commit=commit,
                hashes=hashes,initial_state=init,dropout=drops,cache=cache,schedule=trace,synthetic_validation=rec,
                class_weights=class_weights(data,train["epsilon_w"]).tolist()))
    print("PASS CPU only; no training")


if __name__=="__main__":
    main()
