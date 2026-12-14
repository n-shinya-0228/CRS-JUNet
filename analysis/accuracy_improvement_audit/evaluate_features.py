"""EMA-only CPU audit. No training, no optimizer, no writes to run directories."""
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import time
from collections import Counter, defaultdict
import numpy as np
import torch
import yaml
from audit_common import OUT, ROOT, RUNS, NAMES, groups, dump, table
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"lib/trainer"))
from trainer_PointNet_RawCopyPaste_E1 import validation_dataset, class_weights
from lib.models.SJNet3_PointNet_Gated_Local3 import SJNet3_PointNet_Gated_Local3
from evaluate_pointnet_fixed_alpha_sensitivity import original_predictions

def metrics(raw):
    m = raw.astype(float).copy()
    m[0] = 0; m[:,0] = 0
    d = m.diagonal()
    iou = d/(m.sum(1)+m.sum(0)-d+1e-15)
    per = dict(zip(NAMES[1:], iou[1:]))
    return dict(miou=iou[1:].mean(), acc=d.sum()/(m.sum()+1e-15), **groups(per), **per)

def evaluate():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", choices=["E1c","E1e","E1f","E1g"], required=True)
    p.add_argument("--scans", type=int, default=8, help="0 = full sequence 08 (4071 scans)")
    p.add_argument("--modes", nargs="+", default=["A","B","C","D","s075","s050","s025"],
                   choices=["A","B","C","D","s075","s050","s025"])
    p.add_argument("--drop-loss", action="store_true")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    if not a.tag.isidentifier() or list(OUT.glob(a.tag+"_eval*")): p.error("Choose a new local tag")
    if not 0 <= a.scans <= 4071: p.error("invalid sample count")
    torch.set_num_threads(1)
    path = RUNS[a.run]; ck = path/"best_val.path"
    arch = yaml.safe_load((path/"training_config.yaml").read_text())
    data = yaml.safe_load((path/"dataset_config.yaml").read_text())
    ds = validation_dataset(str(ROOT/"SemanticKitti"), data, arch)
    ix = np.linspace(0, len(ds)-1, a.scans or len(ds), dtype=int)
    model = SJNet3_PointNet_Gated_Local3(in_channels=24, nclasses=20, drop=.3).eval()
    stat = ck.stat()
    obj = torch.load(ck, mmap=True, map_location="cpu", weights_only=False)
    ep = int(obj["epoch"]); model.load_state_dict(obj["model_ema"], strict=True); del obj
    model.requires_grad_(False)
    taps = {}; calls = Counter(); hooks = []
    def capture(k):
        def hook(mod, args, out): taps[k] = out.detach()
        return hook
    for k in ["hand_stem","point_stem","point_context","point_gate","stem_feat"]:
        hooks.append(getattr(model,k).register_forward_hook(capture(k)))
    def count(k):
        def hook(mod, args, out): calls[k] += 1
        return hook
    for k,m in model.named_modules():
        if isinstance(m,torch.nn.Dropout2d): hooks.append(m.register_forward_hook(count(k)))
    book = {k:np.zeros((20,20),dtype=np.int64) for k in a.modes}
    gate = defaultdict(lambda: np.zeros(11)); hist = np.zeros(20,dtype=int)
    loss = defaultdict(lambda: np.zeros(5))
    w = class_weights(data, .01)
    started = time.monotonic()
    with torch.inference_mode():
        for idx in ix:
            feat, mask, labels, *_ = ds[int(idx)]
            x = torch.cat([feat,mask],0)[None].float()
            y = labels.squeeze().long(); obs = mask.squeeze().bool()
            for mode in a.modes:
                v = x.clone()
                if mode == "B": v[:,7:23] = 0
                elif mode == "C": v[:,:7] = 0
                elif mode == "D":
                    vec = v[0,7:23][:,obs]
                    perm = torch.randperm(vec.shape[1], generator=torch.Generator().manual_seed(8100+int(idx)))
                    v[0,7:23][:,obs] = vec[:,perm]
                elif mode.startswith("s"): v[:,7:23] *= int(mode[1:])/100
                logits = model(v)["logits"]
                pred = original_predictions(logits,x).squeeze(0)
                book[mode] += torch.bincount((pred*20+y).flatten(),minlength=400).reshape(20,20).numpy()
                if mode == "A":
                    g = taps["point_gate"][0,:,obs].T.contiguous()
                    norms = [taps[k][0,:,obs].norm(dim=0) for k in ["hand_stem","point_stem","point_context","stem_feat"]]
                    norms.append((taps["point_context"][0,:,obs].T*g).norm(dim=1))
                    vals = torch.stack([g.mean(1),g.square().mean(1),(g<.05).float().mean(1),(g>.95).float().mean(1),*norms],1).numpy()
                    hist += torch.histc(g,bins=20,min=0,max=1).long().numpy()
                    yy = y[obs].numpy(); rr = (obs.nonzero()[:,0].numpy()+.5)*.1
                    den = (feat[3,obs]*500).round().numpy()
                    keys = [("all",np.ones(len(yy),bool))]
                    keys += [(NAMES[i], yy==i) for i in range(20)]
                    keys += [(f"range_{i}",z) for i,z in enumerate([rr<15,(rr>=15)&(rr<30),rr>=30])]
                    keys += [(f"density_{i}",z) for i,z in enumerate([den<=1,(den>1)&(den<=4),den>4])]
                    for k,sel in keys:
                        if sel.any(): gate[k][:10] += np.r_[sel.sum(),vals[sel].sum(0,dtype=float)]
            if a.drop_loss:
                keep = torch.rand(y.shape,generator=torch.Generator().manual_seed(1731+int(idx)))>.10
                logits = model(x*keep)["logits"][0].float()
                prob = logits.softmax(0); pt = torch.gather(prob,0,y[None]).squeeze(0)
                focal = -w[y]*(1-pt)*pt.clamp_min(1e-30).log()
                conf,pred = prob.max(dim=0)
                for i in range(1,20):
                    for k,ms in [("retained",keep),("dropped",~keep)]:
                        s = (y==i)&obs&ms
                        loss[i,k] += [s.sum().item(),focal[s].sum().item(),w[i].item()*s.sum().item(),(pred[s]!=i).sum().item(),conf[s].sum().item()]
    for h in hooks: h.remove()
    result = [dict(mode=k, **metrics(m)) for k,m in book.items()]
    table(a.tag+"_eval_metrics.csv",result)
    if gate:
        rr = []
        for k,v in gate.items():
            n,*rest = v[:10]; u,s,low,high,h,p,l,f,g = np.array(rest)/n
            rr.append(dict(group=k,cells=int(n),gate_mean=u,gate_variance=max(s-u*u,0.),frac_lt05=low,frac_gt95=high,hand_norm=h,point_base_norm=p,local_norm=l,fusion_pre_mask_norm=f,point_gated_norm=g))
        table(a.tag+"_eval_gates.csv",rr)
    if loss:
        table(a.tag+"_eval_drop_loss.csv",[dict(name=NAMES[i],group=k,cells=int(n),focal_numerator=v,focal_weight_sum=wgt,errors=int(e),confidence_sum=c) for (i,k),(n,v,wgt,e,c) in loss.items()])
    dump(a.tag+"_eval.json",dict(checkpoint=str(ck.relative_to(ROOT)),size=stat.st_size,mtime_ns=stat.st_mtime_ns,epoch=ep,params=sum(p.numel() for p in model.parameters()),indices=ix.tolist(),seconds=time.monotonic()-started,dropout_calls=dict(calls),gate_hist_20=hist.tolist(),confusion_pred_by_gt={k:m.tolist() for k,m in book.items()}))
    print(a.run,ep,[(r['mode'],round(100*r['miou'],3)) for r in result],flush=True)
if __name__ == "__main__": evaluate()

