"""Low-load CPU differential checks for E.1j; no real training or cache builds."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import shutil
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import train_pointnet_e1j as j
from train_pointnet_e1j import RUN, prior as i, read, atomic_json, sha256, torch, yaml
import verify_pointnet_e1i as tests
from lib.utils.donor_coverage_e1f import NAMES, SMALL
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti


def check_cp(t):
    cp = t.arch["copy_paste"]
    assert set(NAMES)=={2,3,4,5,6,7,8,18,19}==set(cp["paper"]["allowed_background"])
    assert SMALL==(2,3,6,7,8,18,19)
    assert cp["enabled"] and cp["max_objects_per_scan"]==3 and cp["search_budget"]==24
    # E.1d+ workers read raw scans; Trainer.prepare handles the CP decision.
    t.dataset = SemanticKitti("SemanticKitti",t.data,cp,True)
    t.dataset.enabled = False
    t.workers = 0
    loader = t.loader(0)
    assert loader.dataset.cp is cp and len(loader)==6376
    t.donors = Mock(groups={})
    t.device = torch.device("cpu")
    t.enabled = True
    for draw in (0.,.25,.499999,.50,.500001,.99):
        rng = Mock()
        rng.random.return_value = draw
        sample = dict(epoch=0,index=0,scan_id="00/000000",points=None,packed=None,stats={},placement=None)
        # Stop before CUDA projection. Real sequence guard is left intact.
        with patch.object(tests.cp.np.random,"default_rng",return_value=rng), patch.object(
                tests.cp,"grid",side_effect=StopIteration) as projection:
            try:
                t.prepare(sample)
            except StopIteration:
                assert draw<.5
            assert projection.call_count==int(draw<.5)
            if draw>=.5:
                assert sample["donor_events"]==([],[])
    print("PASS raw loader, trainer CP gate, budget, IDs and cap")


def lifecycle(a):
    rows = read(i.baseline.RUN/"training_history.json")
    # Use archived rows as fixtures, never as E.1j results. Force three D maxima at 20.
    for k in ("miou","miou_small7","miou_cp9"):
        rows[20][k]=1.
    with tempfile.TemporaryDirectory() as folder, patch.object(i,"Trainer",j.Trainer):
        out = Path(folder)
        tests.lifecycle(a,rows,out)
        for file,key in (("best_val","miou"),("best_small7","miou_small7"),("best_cp9","miou_cp9"),("latest",None)):
            state=torch.load(out/(file+".path"),map_location="cpu",weights_only=False)
            assert state["experiment"]=="E.1j" and state["epoch"]==20
            assert state["next_epoch"]==21 and state["next_batch"]==0
            assert state.get("selection")==key
            assert {"optim","scheduler","scaler","rng","model_train","model_ema","coverage","history"}<=state.keys()
            if key:
                assert state["best"][key]==dict(epoch=20,score=1.)
                assert all(torch.equal(v,state["model_ema"][k]) for k,v in state["model"].items())
    print("PASS four CPU fixture checkpoints, comparison_paused, restore at 21, extension guard")


def main():
    if not __debug__ or RUN.resolve()==i.RUN.resolve() or any(RUN.glob("*.path")) or (RUN/"metadata.json").exists():
        raise RuntimeError("Only before E.1j training")
    torch.set_num_threads(1)
    a,d,hashes = j.recipe()
    old=yaml.safe_load((i.RUN/"training_config.yaml").read_text())
    delta=tests.prior.diff(old,a)
    assert delta=={"copy_paste.probability":{"before":.25,"E.1h":.5}}
    assert a["cell_dropout"]=={"probability":.5,"rate":.05} and a["comparison_end_epoch"]==20
    assert a["validation_standard"]=="D" and a["train"]["seed"]==0
    assert a["model"]["dropout"]==.3 and not a["train"]["early_stopping"]["enabled"]
    prev=read(i.RUN/"verification.json")
    g=i.baseline.g
    meta=read(g.RUN/"verification.json")
    spec=read(Path(meta["cache_spec"]))
    assert spec["torch"]==str(torch.__version__) and spec["encoder"]==hashes[a["dataset"]["pointnet"]["encoder"]]
    assert spec["mapping"]==[list(x) for x in sorted(d["learning_map"].items())]
    root=i.baseline.cache_location(spec,19130)/prev["cache_key"]
    assert root==Path(meta["cache_spec"]).parent and (root/"00/000000.npz").is_file()
    print("PASS E.1i inputs, config difference and shared cache",root)
    t=object.__new__(j.Trainer)
    t.arch,t.data=a,d
    check_cp(t)
    torch.manual_seed(0)
    model=tests.prior.SJNet3_PointNet_Gated_Local3(in_channels=24,nclasses=20,drop=.3)
    init=tests.prior.state_digest(model.state_dict())
    assert init==prev["initial_state"]
    opt=torch.optim.AdamW(model.parameters(),lr=a["train"]["lr"],weight_decay=a["train"]["w_decay"])
    i.check_optimizer(opt,model)
    sched=tests.prior.build_scheduler(opt,a["train"])
    schedule=read(i.baseline.RUN/"verification.json")["schedule"]
    for epoch in range(71):
        t.set_epoch_weights(epoch)
        assert t.weights()==schedule[str(epoch)]["weights"]
        assert opt.param_groups[0]["lr"]==schedule[str(epoch)]["lr"]
        opt.step()
        sched.step()
    assert j.Trainer.validate is i.Trainer.validate and j.Trainer.train is i.Trainer.train
    assert j.Trainer.batch_input is i.Trainer.batch_input
    tests.prior.validation_test()
    print("PASS scratch",init,"AdamW WD .01 / parameters, LR, losses, D/A, CP5 CP9 Small7")
    lifecycle(a)
    assert not torch.cuda.is_initialized()
    RUN.mkdir(exist_ok=True)
    atomic_json(RUN/"config_diff_e1i.json",{"copy_paste.probability":{"E.1i":.25,"E.1j":.50}})
    for name,cfg in [("training",a),("dataset",d)]:
        (RUN/f"{name}_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    for p in hashes:
        if Path(p).suffix in (".py",".yaml"):
            dest=RUN/"source"/p
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
    (RUN/"used_files.txt").write_text("".join(f"{v}  {k}\n" for k,v in hashes.items()))
    atomic_json(RUN/"verification.json",dict(cpu="PASS",hashes=hashes,initial_state=init,
        cache_key=root.name,cache_root=str(root),gpu_smoke="not run",baseline=str(i.RUN),
        cpu_checks=["delta","raw loader and CP gate","optimizer","scratch","LR and losses","groups",
                    "D/A","4 checkpoints","epoch 20 pause and 21 restore fixture"]))
    print("PASS CPU only; GPU smoke and training not run")


if __name__=="__main__":
    main()
