import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys
import hashlib
import subprocess
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import torch
from audit_common import *
sys.path.insert(0,str(ROOT))
from lib.models.SJNet3 import SJNet3
from lib.models.SJNet3_PointNet_Gated_Local3 import SJNet3_PointNet_Gated_Local3

def sha(x):return hashlib.sha256(x).hexdigest()
def cmd(*args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def info(name,buf):
    markers=("def forward","def validate","def augmentation","def apply_dropout","def deterministic_labels","def getStats","def __getitem__","def reconstruct","def arm","def _mix_losses","def set_epoch_weights","def build_scheduler","class CombinedDonors","class FocalLoss","def augment(","self.optimizer =","evaluator.addBatch","drop_mask =","self.drop(","PRIORITY_MAP[","scaler=torch.amp","def original_predictions","--cell_sampling")
    return dict(path=name,bytes=len(buf),sha256=sha(buf),anchors=[dict(line=i,code=l.strip()[:200]) for i,l in enumerate(buf.decode(errors="replace").splitlines(),1) if any(s in l for s in markers)][:100] if name.endswith(".py") else [])
def main():
    torch.set_num_threads(1)
    ev={"as_of":datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),"branch":cmd("git","branch","--show-current"),"head":cmd("git","rev-parse","HEAD"),"start":{"time_jst":"2026-12-11 17:50","git_status":"## lab_desk...origin/lab_desk (clean before audit)","pid":2263,"gpu":"RTX 5060 Ti, 14228/16311 MiB, utilization 86%","C_free_GiB_df":27,"WSL_free_GiB_df":648},"files":[],"checkpoints":{},"identities":{}}
    paths=set()
    for k,d in RUNS.items():
        for pattern in ["*.yaml","used_files.txt","training_history.json","copy_paste_statistics.csv","*cp_epoch_history.json","donor_coverage*csv","donor_usage_counts.csv","results.json","verification.json","amp_events.jsonl","source/**/*.py","tfrecord/events*"]:
            paths.update(d.glob(pattern))
        paths.add(d/("log.txt" if k=="8ch" else "train_log.txt"))
        if k!="8ch":
            paths.add(d/"metadata.json"); m=js(d/"metadata.json")["identity"]
            ev["identities"][k]={s:m.get(s) for s in ["validation_manifest_sha256","encoder","initial_state_sha256","db_manifest","cache_key"]}
            for p,h in m.get("code",{}).items():
                f=ROOT/p
                if f.is_file() and f.suffix==".py":
                    paths.add(f)
                    ev["identities"][k].setdefault("runtime_code_vs_worktree",{})[p]={"recorded":h,"matches":sha(f.read_bytes())==h}
        path=d/"best_val.path"
        obj=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        opt=obj["optim"]; g=opt["param_groups"]; record=dict(epoch=int(obj["epoch"]),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,selection=obj.get("selection"),best_val_iou=obj.get("best_val_iou"),ema="model_ema" in obj,group_count=len(g),group0={t:g[0].get(t) for t in ["betas","weight_decay","eps","initial_lr"]})
        if k in ("8ch","E1c","E1e","E1g"):
            n=8 if k=="8ch" else 24
            model=(SJNet3 if n==8 else SJNet3_PointNet_Gated_Local3)(in_channels=n,nclasses=20,drop=.3).eval()
            names=[name for name,_ in model.named_parameters()]
            assert list(model.state_dict())==list(obj["model_ema"]) and len(names)==len(g[0]["params"])
            counts=Counter(); handles=[]
            def hook(key):
                def record_count(*_):counts[key]+=1
                return record_count
            for name,mod in model.named_modules():
                if isinstance(mod,torch.nn.Dropout2d): handles.append(mod.register_forward_hook(hook(name)))
            # ASPP circular padding needs the native angular extent.
            with torch.inference_mode():model(torch.zeros(1,n,64,512))
            for h in handles:h.remove()
            record.update(params=sum(p.numel() for p in model.parameters()),dropout_calls=dict(counts),
                          optimizer_state_missing=[s for s,i in zip(names,g[0]["params"]) if i not in opt["state"]],
                          batchnorm_modules=[s for s,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)])
            del model
        ev["checkpoints"][k]=record;del obj,opt
    for d in (ROOT/"log_pointnet").glob("*step[CD]*"):
        if "preflight" in d.name or "before_resume" in d.name:continue
        for pat in ["arch_cfg.yaml","used_files.txt","best_validation.json","best_ema_soft.json","results.csv","results.json","per_class_iou.csv","log.txt","tfrecord/events*"]:
            paths.update(d.glob(pat))
    for p in ["train_point_encoder.py","generate_point_features.py","point_encoder_runs/best_point_encoder.pth","point_encoder_runs/best_point_pretrain_full.pth","lib/utils/laserscan_Pointnet.py","lib/utils/laserscan_Polar4.py","lib/utils/pointnet_c2_recipe_e1.py","lib/utils/pointnet_copy_paste_e0.py","lib/utils/raw_point_copy_paste_e0b.py","lib/utils/raw_point_copy_paste_e1e.py","lib/utils/raw_point_copy_paste_e0c.py","lib/utils/partial_regen_e1g.py","lib/utils/ioueval.py","lib/models/SJNet3_PointNet*.py","lib/models/SJNet3.py","lib/trainer/trainer_PointNet_RawCopyPaste_E1.py","lib/dataset/SemanticKitti_PointNet*.py","train_pointnet_e1g.py","resume_pointnet_e1f_amp.py","train_pointnet_paper_e1f.py","evaluate_pointnet_fixed_alpha_sensitivity.py","copy_paste_database*/manifest.json","log_pointnet/*E0c*/*reconstruction_report.md","log_pointnet/*E0c*/historical_trainer*.py","log_pointnet/*E0c*/raw_copy_paste_integrity.json"]:paths.update(ROOT.glob(p))
    paths.update((ROOT/"log_pointnet").glob("*E0_copy_paste_integrity/integrity_report.md"))
    paths.update((ROOT/"log_pointnet").glob("*stepC*/best_summary.json"))
    paths.update((ROOT/"log_pointnet").glob("*stepD*/status.json"))
    paths.update((ROOT/"log_pointnet").glob("*stepE1*/source/**/*.py"))
    paths.update((RUNS["E1g"]).glob("cache_generations/*/*/spec.json"))
    for p in sorted(paths):
        if p.is_file(): ev["files"].append(info(str(p.relative_to(ROOT)),p.read_bytes()))
    for p in ["lib/trainer.py","lib/models/SJNet3.py","lib/dataset/Parser.py","lib/dataset/SemanticKitti_Polar9.py"]:
        key="c873d608:"+p; b=subprocess.check_output(["git","show",key],cwd=ROOT)
        ev["files"].append({**info(key,b),"same_as_worktree":(ROOT/p).is_file() and (ROOT/p).read_bytes()==b})
    for p in ["lib/models/SJNet3_PointNet_Gated_Local3_Alpha.py","lib/models/SJNet3_PointNet_Gated_Local3_SpatialAlpha.py","lib/trainer/trainer_PointNet_Gated_StableLR.py"]:
        key="c0a0716:"+p
        ev["files"].append(info(key,subprocess.check_output(["git","show",key],cwd=ROOT)))
    ev["legacy_best_log_lines"]=[i for i,l in enumerate((RUNS["8ch"]/"log.txt").open(),1) if "mIoU 0.524 |" in l]
    ev["hash_scope"]="SHA256 is over the stated byte count at read time (active logs may append). Large segmentation checkpoint files are identified by path/size/mtime and CPU-mapped metadata, not fully rehashed."
    enc=torch.load(ROOT/"point_encoder_runs/best_point_encoder.pth",map_location="cpu",weights_only=True)
    full=torch.load(ROOT/"point_encoder_runs/best_point_pretrain_full.pth",map_location="cpu",weights_only=False)
    ev["encoder_full_match"]=enc.keys()==full["encoder"].keys() and all(torch.equal(v,full["encoder"][k]) for k,v in enc.items())
    ev["pretrain"]={k:full[k] for k in ("epoch","val_miou","val_accuracy","small_miou","feature_dim","num_classes")}
    logs=[json.loads(l) for l in (RUNS["E1g"]/"amp_events.jsonl").read_text().splitlines() if l.strip()]
    ev["amp"]={"counts":dict(Counter(l["event"] for l in logs)),"latest":logs[-1],"scales":sorted({r["scale"] for r in logs if "scale" in r})}
    ev["log_tail"]= (RUNS["E1g"]/"train_log.txt").read_text().splitlines()[-4:]
    dump("source_evidence.json",ev)
if __name__=="__main__":main()

