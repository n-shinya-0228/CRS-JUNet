"""Attribute reduced losses on fixed real training inputs, without fitting anything."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from audit_common import *
sys.path[:0]=[str(ROOT/"lib/trainer"),str(ROOT)]
from trainer_PointNet_RawCopyPaste_E1 import augmentation,class_weights,FocalLoss,SobelFilter
from lib.models.SJNet3_PointNet_Gated_Local3 import SJNet3_PointNet_Gated_Local3
from lib.utils.raw_point_copy_paste_e0c import stable_seed
from lib.utils.pointnet_copy_paste_e0 import normalize_handcrafted
from lib.losses.Lovasz_Softmax import lovasz_grad,flatten_probas,Lovasz_softmax

def main():
    torch.set_num_threads(1)
    d=RUNS["E1g"];cache=next((d/"cache_generations").glob("*/*/spec.json")).parent
    scat=[r for r in rows(OUT/"cell_sample_scans.csv") if not int(r["objects"])]
    # Balanced dropout exposure; no pasted scans in this paired, descriptive measurement.
    scans=sorted(sum(([r for r in scat if r["drop_active"]==s][:6] for s in ("True","False")),[]),key=lambda r:int(r["index"]))
    assert len(scans)==12
    model=SJNet3_PointNet_Gated_Local3(in_channels=24,nclasses=20,drop=.3).eval()
    ck=torch.load(d/"best_val.path",weights_only=False,map_location="cpu",mmap=True);assert ck["epoch"]==14
    model.load_state_dict(ck["model_ema"]);model.requires_grad_(False);del ck
    w=class_weights(yaml.safe_load((d/"dataset_config.yaml").read_text()),.01)
    record=next(r for r in js(d/"training_history.json") if r["epoch"]==14)
    weights=record["loss_weights"]; focal=FocalLoss(w,gamma=1,ignore_index=0); sob=SobelFilter()
    rr=[]; per=defaultdict(lambda:np.zeros(5))
    with torch.inference_mode():
        for batch in range(4):
            pred=defaultdict(list); labels=[]; masks=[]; ids=[]
            for r in scans[batch*3:3*batch+3]:
                with np.load(cache/(r["scan"]+".npz"),allow_pickle=False) as f:
                    c=f["cells"].astype("i8")
                    x=torch.zeros(24,512**2);x[:23,c]=torch.from_numpy(f["values"].astype("f4"));x[23,c]=1
                    x[:7]=normalize_handcrafted(x[:7])
                    y=torch.zeros(512**2,dtype=torch.long);y[c]=torch.from_numpy(f["labels"].astype("i8"))
                x,y,_=augmentation(dict(hybrid24=x.view(24,512,512),label=y.view(512,512),paste_mask=torch.zeros(1,512,512)),stable_seed(14,int(r["index"]),"regular_augmentation"))
                labels.append(y);masks.append(x[23]);ids.append(r["scan"])
                for k,v in model(x[None]).items():pred[k].append(v)
            y=torch.stack(labels); m=torch.stack(masks); gone=(m==0)&(y!=0)
            out={k:torch.cat(v) for k,v in pred.items()}
            parts={}
            for name,key in [("main_focal","logits"),("aux2","aux2"),("aux4","aux4"),("aux8","aux8")]:
                logpt=out[key].log_softmax(1).gather(1,y[:,None]).squeeze(1)
                numer=-w[y]*(1-logpt.exp())*logpt
                full=focal(out[key],y).item();den=w[y].sum().item()
                assert abs(full-numer.sum().item()/(den+1e-6))<1e-5
                parts[name]=(full,numer[gone].sum().item()/(den+1e-6))
                if key=="logits":
                    conf,p=out[key].softmax(1).max(1)
                    for i in range(1,20):
                        for group,sel in [("dropped",gone),("retained",m.bool())]:
                            s=(y==i)&sel
                            per[i,group]+=[s.sum().item(),numer[s].sum().item(),w[i].item()*s.sum().item(),(p[s]!=y[s]).sum().item(),conf[s].sum().item()]
            prob=out["logits"].softmax(1); flat,target=flatten_probas(prob,y,0); dmask=gone[y!=0]; ls=[]
            for i in target.unique():
                fg=(target==i).float();err,perm=(fg-flat[:,i]).abs().sort(descending=True)
                term=err*lovasz_grad(fg[perm]);ls.append([term.sum().item(),term[dmask[perm]].sum().item()])
            parts["lovasz"]=np.mean(ls,0); assert abs(parts["lovasz"][0]-Lovasz_softmax(ignore=0)(prob,y).item())<1e-5
            tar=(sob(y.float()[:,None])>.1).float()*m[:,None]
            loss=F.binary_cross_entropy_with_logits(out["boundary"],tar,reduction="none")
            parts["boundary"]=((loss*m[:,None]).sum().item()/(m.sum().item()+1e-6),0.)
            parts["total"]=tuple(sum(weights[k]*v[i] for k,v in parts.items()) for i in range(2))
            for k,(total,drop) in parts.items():
                rr.append(dict(batch=batch,scans=" ".join(ids),component=k,weight=weights.get(k,1),loss=total,attributed_dropped=drop,frac_dropped=drop/total,valid_cells=int((y!=0).sum()),dropped_cells=int(gone.sum())))
    table("train_sample_loss_partition.csv",rr)
    table("train_sample_class_loss.csv",[dict(name=NAMES[i],group=k,cells=int(n),focal_numerator=v,weight_sum=d,errors=int(e),confidence_sum=c) for (i,k),(n,v,d,e,c) in per.items()])
if __name__=="__main__":main()

