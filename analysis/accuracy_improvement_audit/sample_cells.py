"""Seeded CPU-only sample, no write through the production cache API."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
from collections import defaultdict
import numpy as np
import torch
import yaml
from audit_common import *
sys.path.insert(0,str(ROOT))
from lib.dataset.SemanticKitti_PointNet_RawCopyPaste_E1 import SemanticKitti
from lib.utils.raw_point_copy_paste_e1e import augment, CombinedDonors
from lib.utils.raw_point_copy_paste_e0b import deterministic_labels, map_semantic
from lib.utils.partial_regen_e1g import projection, digest
from lib.utils.pointnet_copy_paste_e0 import normalize_handcrafted

RANGES=["0_15","15_30","30_51.2"]
def rangeof(ids):
    return np.digitize((ids//512+.5)*.1,[15,30])

def keepmask(seed):
    g=torch.Generator().manual_seed(seed)
    shift=int(torch.randint(512,(1,),generator=g))
    flip=torch.rand(1,generator=g).item()>.5
    active=torch.rand(1,generator=g).item()>.5
    keep=torch.ones(512,512,dtype=torch.bool) if not active else torch.rand(512,512,generator=g)>.1
    if flip: keep=keep.flip(-1)
    return torch.roll(keep,-shift,-1).numpy().ravel(),active

def main():
    torch.set_num_threads(1); d=RUNS["E1g"]; a=yaml.safe_load((d/"training_config.yaml").read_text())
    data=yaml.safe_load((d/"dataset_config.yaml").read_text()); mp=data["learning_map"]
    ds=SemanticKitti(ROOT/"SemanticKitti",data,a["copy_paste"],enabled=False);ds.epoch=14
    db=CombinedDonors(ds.database,a["copy_paste"]["new_database"])
    cache=next((d/"cache_generations").glob("*/*/spec.json")).parent
    rng=np.random.default_rng(1211); indices=np.sort(rng.choice(len(ds),160,replace=False))
    fs=defaultdict(list); cross=np.zeros((23,23)); sample=[]; drop=defaultdict(lambda:np.zeros(2,np.int64))
    pop=defaultdict(lambda:np.zeros(6,np.int64)); objects=defaultdict(list)
    def collect(key, sel, dropped):
        drop[key]+=[np.count_nonzero(sel),np.count_nonzero(sel&dropped)]
    def stat(k,X):
        if not len(X):return
        n=len(X); ds=fs[k]
        if not ds: ds.extend([0,np.zeros(23),np.zeros(23),np.full(23,np.inf),np.full(23,-np.inf),np.zeros(23),np.zeros(2)])
        ds[0]+=n;ds[1]+=X.sum(0);ds[2]+=(X*X).sum(0);ds[3]=np.minimum(ds[3],X.min(0));ds[4]=np.maximum(ds[4],X.max(0));ds[5]+=(X==0).sum(0)
        ds[6]+=[np.linalg.norm(X[:,:7],axis=1).sum(),np.linalg.norm(X[:,7:],axis=1).sum()]
    for idx in indices:
        s=ds[int(idx)]; scan=s["scan_id"]; n=len(s["packed"]); base_file=cache/(scan+".npz")
        with np.load(base_file,allow_pickle=False) as f:
            assert str(f["scan"])==scan and str(f["raw_hash"])==digest(s["points"],s["packed"])
            old=f["index"]; cells=f["cells"]; oldlabels=f["labels"]; v=f["values"].astype("f4")
        v[:7]=normalize_handcrafted(torch.from_numpy(v[:7])).numpy()
        X=v.T.astype("f8"); cross+=X.T@X;stat("all",X)
        dens=np.bincount(old[old>=0],minlength=512**2)[cells]
        for c in range(20):stat("class_"+NAMES[c],X[oldlabels==c])
        for r in range(3):stat("range_"+RANGES[r],X[rangeof(cells)==r])
        for name,sel in [("1",dens==1),("2_4",(dens>=2)&(dens<=4)),("5plus",dens>=5)]:stat("density_"+name,X[sel])
        augment(s,db,mp,a["copy_paste"],torch.device("cpu"))
        pk=s["packed"]; pts=s["points"]
        extra=projection(pts[n:],torch.device("cpu")) if len(pk)>n else np.empty(0,np.int32)
        ix=np.r_[old,extra]; valid=ix>=0; co,inv=np.unique(ix[valid],return_inverse=True)
        after=deterministic_labels(co,inv,pk[valid],mp).numpy().ravel()
        before=np.zeros(512**2,dtype=int);before[cells]=oldlabels
        unchanged=cells[~np.isin(cells,extra)]
        assert np.array_equal(before[unchanged],after[unchanged])
        obs=np.zeros(512**2,bool);obs[co]=True; touched=np.zeros_like(obs);touched[extra[extra>=0]]=True
        keep,active=keepmask(s["augmentation_seed"]); dr=~keep
        select=[("all",np.ones_like(obs)),("observed",obs),("valid",after!=0),("original_untouched",(after!=0)&~touched),("donor_touched",(after!=0)&touched)]
        for k,sel in select:collect(("all_scans",k),sel,dr)
        if active:
            for k,sel in select:collect(("applied_scans",k),sel,dr)
        y=after[co]; rr=rangeof(co); dd=dr[co]
        for c in range(1,20):
            collect(("class",NAMES[c]),y==c,dd)
        for r in range(3):collect(("valid_range",RANGES[r]),(y!=0)&(rr==r),dd)
        learn=map_semantic(pk,mp); point_r=np.digitize(np.hypot(pts[:,0],pts[:,1]),[15,30,51.2])
        ids=(pk.astype(np.uint32)>>16).astype("i8")
        for src,sel in [("original",np.arange(len(pk))<n),("donor",np.arange(len(pk))>=n)]:
            sp=valid&sel
            b=before if src=="original" else after
            if src=="original": sid=cells; sl=before[cells]
            else: sid=np.unique(extra[extra>=0]);sl=after[sid]
            for c in range(1,20):
                ind=sel&(learn==c); 
                for r in range(3):
                    pp=ind&(point_r==r);sc=sid[(sl==c)&(rangeof(sid)==r)]
                    vec=pop[src,c,r]; vec[:3]+=[pp.sum(),len(sc),np.sum(pp&(ids==0))]
                    if src=="original":
                        vec[3]+=np.sum((y==c)&(rr==r));vec[4]+=np.sum((oldlabels==c)&(rangeof(cells)==r))
                    else:
                        vec[3]+=np.sum(touched[co]&(y==c)&(rr==r));vec[4]+=np.sum(touched[co]&(y==c)&(rr==r)&~np.isin(co,cells))
            usable=sp&(ids>0)&(learn>0)
            # A physical ID can span classes; retain unique class/instance/cell triples.
            triple=np.unique((learn[usable].astype("i8")*65536+ids[usable])*262144+ix[usable])
            idclass,cell=np.divmod(triple,262144)
            for key in np.unique(idclass):
                c=int(key//65536);cc=cell[idclass==key];r=int(np.median(rangeof(cc)))
                kept=cc[after[cc]==c]
                orig_match=cc[b[cc]==c]; arr=objects[src,c,r]
                arr.append((len(cc),len(orig_match),len(kept),int(dr[kept].sum()),active))
        sample.append(dict(index=int(idx),scan=scan,drop_active=active,added_points=len(extra),objects=sum(s["stats"]["class_successes"].values()),occupied=len(co)))
    table("cell_sample_scans.csv",sample)
    table("drop_cell_counts.csv",[dict(group=g,subset=k,cells=int(v[0]),erased=int(v[1]),rate=v[1]/v[0] if v[0] else None) for (g,k),v in drop.items()])
    rr=[]
    for (src,c,r),seq in objects.items():
        v=np.asarray(seq); ok=v[:,2]>0; q=v[ok]; rr.append(dict(source=src,name=NAMES[c],median_range=RANGES[r],identified=len(v),with_valid_teacher=len(q),mean_occupied=v[:,0].mean(),median_occupied=np.median(v[:,0]),median_valid=np.median(q[:,2]) if len(q) else None,part_erased=int(np.sum((q[:,3]>0)&(q[:,3]<q[:,2]))),all_erased=int(np.sum(q[:,3]==q[:,2])),any_erased=int(np.sum(q[:,3]>0)),active_with_valid=int(q[:,4].sum()),valid_cells=int(q[:,2].sum()),erased_cells=int(q[:,3].sum())))
    table("instance_dropout_sample.csv",rr)
    table("point_cell_population_sample.csv",[dict(source=s,name=NAMES[c],range_m=RANGES[r],points=int(v[0]),pre_cells_or_post_touched_cells=int(v[1]),id_zero_points=int(v[2]),post_gt_or_touched_gt=int(v[3]),pre_gt_or_new_touched_gt=int(v[4])) for (s,c,r),v in pop.items()])
    rr=[]
    for k,(n,total,sq,lo,hi,z,norm) in fs.items():
        for i in range(23):
            rr.append(dict(subset=k,channel=i,cells=n,mean=total[i]/n,std=np.sqrt(max(0,sq[i]/n-(total[i]/n)**2)),minimum=lo[i],maximum=hi[i],fraction_zero=z[i]/n,mean_hand_norm=norm[0]/n,mean_point_norm=norm[1]/n))
    table("feature_distributions.csv",rr)
    n,t,*_=fs["all"];cov=cross/n-np.outer(t/n,t/n);std=np.sqrt(cov.diagonal());corr=cov/np.outer(std,std)
    table("feature_correlations.csv",[dict(ch1=i,ch2=j,pearson=corr[i,j]) for i in range(23) for j in range(i+1,23)])
if __name__=="__main__":main()

