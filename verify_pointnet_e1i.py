"""CPU-only E.1i differential checks. No training or cache building."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import copy
import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import train_pointnet_e1i as i
from train_pointnet_e1i import RUN, baseline as h, read, torch, yaml, sha256, atomic_json
import verify_pointnet_e1h as prior
import lib.utils.raw_point_copy_paste_e1e as cp


def probabilities(a):
    for v in (0., .249999, .25, .250001, .49, .5):
        rng = Mock()
        rng.random.return_value = v
        with patch.object(cp.np.random,"default_rng",return_value=rng), patch.object(
                cp,"check_sequence",side_effect=StopIteration):
            try:
                cp.augment(dict(epoch=0,index=0,scan_id="00/000000"),None,None,a["copy_paste"],"cpu")
            except StopIteration:
                assert v < .25
            else:
                assert v >= .25
    sample = dict(hybrid24=torch.ones(24,512,512),label=torch.full((512,512),7),
                  paste_mask=torch.ones(1,512,512))
    values = torch.tensor([.04999,.05,.05001,.08]).repeat(512,128)
    for gate in (.49,.5,.51):
        with patch.object(torch,"rand",side_effect=[torch.tensor([.2]),torch.tensor([gate]),values]):
            x,y,p = h.augment_input(sample,0,a["cell_dropout"])
        keep = values>.05 if gate>.5 else torch.ones_like(values,dtype=torch.bool)
        assert torch.equal(x,keep.expand_as(x)) and torch.equal(p,keep.expand_as(p))
        assert torch.equal(y,sample["label"])


def lifecycle(a,rows,out):
    # End of epoch fixture, using CPU stand-ins for training and evaluation only.
    t = object.__new__(i.Trainer)
    t.arch,t.data,t.identity,t.output = a,{},{"mode":"E.1i"},out
    t.next_epoch,t.next_batch,t.elapsed_seconds = 20,6376,0.
    t.history,t.epoch_reports,t.counts = rows[:20],[],{}
    t.device,t.tb = torch.device("cpu"),None
    t.model = torch.nn.Linear(1,1)
    t.ema_model = copy.deepcopy(t.model)
    t.optimizer = torch.optim.AdamW(t.model.parameters(),lr=.002,weight_decay=a["train"]["w_decay"])
    t.scheduler = prior.build_scheduler(t.optimizer,a["train"])
    t.scaler = torch.amp.GradScaler("cpu")
    t.early_stopping = Mock()
    t.early_stopping.state_dict.return_value = {}
    t.cover = Mock(current={"scans":Counter()},total={"pasted":Counter()},epoch=20)
    t.cover.rows.return_value = []
    t.cover.state.return_value = {}
    t.export = Mock()
    t.loader = Mock(return_value=[])
    t.amp_events = Mock(return_value=[])
    t.validate = Mock(return_value={k:rows[20][k] for k in (
        "miou","accuracy","class_iou","miou_small7","miou_cp9","miou_cp5","loss","validation_components")})
    t.partial = dict(epoch_seconds=0,confusion=torch.eye(20,dtype=torch.long),
                     meters=dict(loss=1.,scans=1,cp=[],acc=1.,iou=1.,gradient_norm=2.,
                                 components=Counter(rows[20]["training_components"])))
    with patch.object(i.signal,"signal"),patch.object(i,"summarize_cp",return_value={}), \
            patch.object(torch.cuda,"get_rng_state_all",return_value=[]),patch.object(torch.cuda,"set_rng_state_all"):
        for _ in range(20):
            t.optimizer.step()
            t.scheduler.step()
        assert t.optimizer.param_groups[0]["lr"]==rows[20]["lr"]
        t.optimizer.step()
        t.train()
        result = read(out/"results.json")
        assert result["status"]=="comparison_paused" and result["completed_epoch"]==20
        assert read(out/"comparison_epoch20.json")["last"]["epoch"]==20
        t.restore(out/"latest.path")
        assert (t.next_epoch,t.next_batch)==(21,0)
        assert t.optimizer.param_groups[0]["lr"]==rows[21]["lr"]
        try:
            t.train()
        except ValueError as exc:
            assert "Comparison complete" in str(exc)
        else:
            raise AssertionError("unguarded extension")
        t.loader.side_effect = StopIteration
        try:
            t.train(extend=True)
        except StopIteration:
            t.loader.assert_called_with(21,0)
        else:
            raise AssertionError("extension did not reach 21")


def main():
    if not __debug__ or RUN.resolve()==h.RUN.resolve() or any(RUN.glob("*.path")) or (RUN/"metadata.json").exists():
        raise RuntimeError("Preparation only")
    torch.set_num_threads(3)
    a,d,hashes = i.recipe()
    rows = read(h.RUN/"training_history.json")
    assert [r["epoch"] for r in rows]==list(range(31))
    assert read(h.RUN/"results.json")["status"]=="comparison_paused"
    old = yaml.safe_load((h.RUN/"training_config.yaml").read_text())
    delta = prior.diff(old,a)
    assert {k:(v["before"],v["E.1h"]) for k,v in delta.items()}=={
        "cell_dropout.rate":(.10,.05),"copy_paste.probability":(.5,.25),
        "train.w_decay":(.005,.01),"comparison_end_epoch":(30,20)}
    for v in delta.values():
        v["E.1i"]=v.pop("E.1h")
    for p in (h.RUN/"source").rglob("*"):
        if p.is_file():
            assert sha256(p)==sha256(p.relative_to(h.RUN/"source"))
    print("PASS E.1h snapshots, frozen recipe and exactly four overrides")
    probabilities(a)
    print("PASS CP and dropout boundary draws, all channels, paste and labels")
    torch.manual_seed(0)
    model = prior.SJNet3_PointNet_Gated_Local3(in_channels=24,nclasses=20,drop=.3)
    digest = prior.state_digest(model.state_dict())
    saved = read(h.RUN/"verification.json")
    assert digest==saved["initial_state"]=="043929d1807ae2ae6eb589c0a634ca67e3e8e6711541bf422fe9410608da359e"
    opt = torch.optim.AdamW(model.parameters(),lr=a["train"]["lr"],weight_decay=a["train"]["w_decay"])
    i.check_optimizer(opt,model)
    sched = prior.build_scheduler(opt,a["train"])
    t = object.__new__(i.Trainer)
    t.arch = a
    for epoch in range(71):
        t.set_epoch_weights(epoch)
        ref = saved["schedule"][str(epoch)]
        assert opt.param_groups[0]["lr"]==ref["lr"] and t.weights()==ref["weights"]
        opt.step()
        sched.step()
    assert i.Trainer.validate is h.Trainer.validate and i.Trainer.checkpoint is h.Trainer.checkpoint
    prior.validation_test()
    print("PASS seed 0 init, AdamW group WD .01, LR and loss 0..70, D/A and best selection")
    verified = read(h.g.RUN/"verification.json")
    spec = read(Path(verified["cache_spec"]))
    assert spec["gpu"]=="NVIDIA GeForce RTX 5060 Ti" and spec["torch"]==str(torch.__version__)
    parent = h.cache_location(spec,19130)
    assert saved["cache"]["key"]==verified["cache"]["key"]
    assert (parent/saved["cache"]["key"]/"00/000000.npz").is_file()
    print("PASS E.1g cache signature, archived evidence reused; no rebuild")
    report = i.window(rows[:21])
    for k,(expected,epoch) in zip(("miou","miou_small7","miou_cp9"),[(53.1420,15),(44.2484,14),(45.1392,15)]):
        assert report["best"][k]["epoch"]==epoch and abs(100*report["best"][k]["score"]-expected)<.000051
    assert abs(report["last"]["miou"]*100-51.4830)<.000051
    assert abs(report["last5_mean"]["miou"]*100-51.9584)<.0001
    print("PASS E.1h reference window",report["at_best"],report["last5_mean"]["miou"])
    with tempfile.TemporaryDirectory() as tmp:
        lifecycle(a,rows,Path(tmp))
    assert not torch.cuda.is_initialized()
    print("PASS CPU fixture: epoch 20 pause/save/restore, epoch 21 approval guard")
    RUN.mkdir(exist_ok=True)
    atomic_json(RUN/"config_diff_e1h.json",delta)
    atomic_json(RUN/"reference_e1h_epoch20.json",report)
    for name,cfg in [("training",a),("dataset",d)]:
        (RUN/f"{name}_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    for p in hashes:
        if Path(p).suffix in (".py",".yaml"):
            dst = RUN/"source"/p
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dst)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    (RUN/"used_files.txt").write_text("HEAD="+commit+"\n"+"".join(f"{v}  {k}\n" for k,v in hashes.items()))
    atomic_json(RUN/"verification.json",dict(cpu="PASS",hashes=hashes,initial_state=digest,
        cache_key=saved["cache"]["key"],commit=commit,weight_decay=opt.param_groups[0]["weight_decay"],
        tests=["delta","CP/drop boundaries","LR and weights","D/A and selection","cache","pause/resume fixture"],
        gpu_smoke="not run"))


if __name__=="__main__":
    main()
