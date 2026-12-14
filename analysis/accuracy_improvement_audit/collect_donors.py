from collections import defaultdict
import math
import numpy as np
from audit_common import *

def distributions(a,b):
    a=np.array(a);b=np.sort(b);n=len(b);total=b.sum();u=np.count_nonzero(b)
    return dict(registered=n,selected=int(a.sum()),pasted=int(total),unique=int(u),unused=n-int(u),
                pct_coverage=100*u/n,pct_success=100*total/a.sum() if a.sum() else None,
                mean_per_registered=b.mean(),mean_per_used=total/u if u else 0,
                q25=np.quantile(b,.25),median=np.median(b),q75=np.quantile(b,.75),q90=np.quantile(b,.9),
                q95=np.quantile(b,.95),q99=np.quantile(b,.99),maximum=int(b[-1]),
                gini=(np.dot(2*np.arange(1,n+1)-n-1,b)/(n*total)) if total else 0,
                top10pct_share=(b[-math.ceil(n*.1):].sum()/total) if total else 0)
def main():
    rr=[]; classes=[]; per_epoch=[]; guides=[]; donorrows=[]; manifest=defaultdict(list)
    for path in sorted(ROOT.glob("copy_paste_database*/manifest.json")):
        for r in js(path):manifest[r["learning_id"]].append(r)
    for cid,group in sorted(manifest.items()):
        tracks=defaultdict(list)
        for r in group:
            if int(r["source_instance_id"])>0 and r.get("method")!="semantic_cluster":
                tracks[r["source_sequence"],r["source_instance_id"]].append(int(r["source_frame"]))
        neighbor=sum(sum(any(f+s in fs for s in [-1,1]) for f in fs) for fs in map(set,tracks.values()))
        guides.append(dict(name=NAMES[cid],registered=len(group),id_based=sum(map(len,tracks.values())),seq_instance_groups=len(tracks),same_id_adjacent_frame_entries=neighbor,cluster_or_no_id=len(group)-sum(map(len,tracks.values()))))
    table("donor_track_proxies.csv",guides)
    for k,d in list(RUNS.items())[1:]:
        h=js(d/"training_history.json"); end=h[-1]["epoch"]
        side = next(iter(d.glob("*cp_epoch_history.json")),None);more=js(side) if side else {}
        for r in rows(d/"copy_paste_statistics.csv"):
            ep=int(r["epoch"])
            if ep>end:continue
            a,b=map(json.loads,[r["class_attempts"],r["class_successes"]])
            pre,post=map(json.loads,[r["labels_before"],r["labels_after"]])
            sr=more.get(str(ep),{}); byn=sr.get("success_count_histogram",{})
            n=int(r["scans"]); ok=int(r["successful_scans"]); nt=int(r["attempted_scans"])
            total=sum(b.values());hist=[int(r.get("scans_with_"+str(i),sr.get("scans_with_"+str(i),byn.get(str(i),0)))) for i in range(4)]
            if k in ("E1a","E1b"):hist=[n-ok,ok,0,0]
            assert sum(hist)==n and sum(i*v for i,v in enumerate(hist))==total
            per_epoch.append(dict(run=k,epoch=ep,scans=n,attempted_scans=nt,successful_scans=ok,total_objects=total,**{"scans_"+str(i):v for i,v in enumerate(hist)},added_points=r["added_points"],removed_points=r["removed_points"],new_observed_cells=r["new_observed_cells"]))
            for cid in range(1,20):
                row=dict(run=k,epoch=ep,name=NAMES[cid],selected=a.get(str(cid),0),pasted=b.get(str(cid),0),before_points=pre[cid],after_points=post[cid],net_points=post[cid]-pre[cid],before_point_share=pre[cid]/sum(pre),after_point_share=post[cid]/sum(post))
                classes.append(row)
                if k not in ("E1g","E1f") and cid in CP9:
                    rr.append(dict(run=k,epoch=ep,period="epoch_no_id_log",name=NAMES[cid],registered=(len(manifest[cid]) if cid in (CP9 if k=="E1e" else CP9[:5]) else None),selected=row["selected"],pasted=row["pasted"],pct_success=100*row["pasted"]/row["selected"] if row["selected"] else None))
        if k not in ("E1f","E1g"):continue
        stored={s:{(int(r["epoch"]),int(r["learning_id"])):r for r in rows(d/("donor_coverage_"+f+".csv"))} for s,f in [("epoch","by_epoch"),("cumulative","cumulative")]}
        for ep in range(end+1):
            group=defaultdict(list)
            for r in rows(d/"donor_usage_by_epoch"/f"epoch_{ep:03d}.csv"):
                group[int(r["learning_id"])].append(tuple(int(r[t]) for t in ("epoch_selected","epoch_pasted","cumulative_selected","cumulative_pasted")))
            for cid,g in group.items():
                a,b,c,e=np.array(g).T
                for s,arr,arr2 in [("epoch",a,b),("cumulative",c,e)]:
                    v=distributions(arr,arr2); ref=stored[s][ep,cid]
                    assert (v["pasted"],v["unique"],v["selected"])==tuple(int(ref[t]) for t in ("pasted","unique_pasted","selected"))
                    rr.append(dict(run=k,epoch=ep,period=s,name=NAMES[cid],**v))
                if k=="E1g" and ep==end: donorrows.append((cid,e))
        # Latest snapshot and final archived epoch must refer to the same completed epoch.
        current=list(rows(d/"donor_usage_counts.csv"))
        if int(current[0]["epoch"])==end:
            assert sum(int(r["cumulative_pasted"]) for r in current)==sum(int(stored["cumulative"][end,c]["pasted"]) for c in CP9)
    table("copy_paste_epoch.csv",per_epoch);table("copy_paste_class_epoch.csv",classes);table("donor_usage_analysis.csv",rr)
    g=[r for r in per_epoch if r["run"]=="E1g"]; n=len(g); avg=lambda key:sum(r[key] for r in g)/n
    base=avg("total_objects");forecast=[]
    for label,p,cap in [("baseline",.5,3),("A",.25,3),("B",.5,2),("C",.5,1),("D",.75,3),("E",0.,0)]:
        total=p/.5*sum(min(cap,j)*avg("scans_"+str(j)) for j in range(4))
        for cid,usage in donorrows:
            cc=[r for r in classes if r["run"]=="E1g" and r["name"]==NAMES[cid]]
            K=total/base*usage.sum()/n;q=usage/usage.sum()
            U=float((-np.expm1(K*np.log1p(-q))).sum()) if K else 0
            added=np.mean([r["net_points"] for r in cc])*total/base
            orig=np.mean([r["before_points"] for r in cc])
            forecast.append(dict(arm=label,prob=p,cap=cap,name=NAMES[cid],objects_all=total,objects_class=K,estimated_unique=U,coverage_pct=100*U/len(q),uses_per_registered=K/len(q),uses_per_expected_unique=K/U if U else 0,repeat_events=K-U,estimated_net_points=added,post_to_pre_points=1+added/orig))
    table("cp_dose_forecast.csv",forecast)
if __name__=="__main__":main()

