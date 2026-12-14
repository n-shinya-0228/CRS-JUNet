"""Small derived tables. Originals and CP measure different questions."""
from collections import defaultdict
from audit_common import *

def main():
    cells=list(rows(OUT/"point_cell_population_sample.csv")); objs=list(rows(OUT/"instance_dropout_sample.csv"))
    scans=len(list(rows(OUT/"cell_sample_scans.csv")))
    def total(data,key):return sum(int(r[key]) for r in data)
    arr=[]
    for name in NAMES[1:]:
        for dist in ["all","0_15","15_30","30_51.2"]:
            c=[r for r in cells if r["name"]==name and (dist=="all" or r["range_m"]==dist)]
            o=[r for r in objs if r["name"]==name and (dist=="all" or r["median_range"]==dist)]
            orig=[r for r in c if r["source"]=="original"];don=[r for r in c if r["source"]=="donor"]
            n=sum(int(r["identified"]) for r in o if r["source"]=="original")
            k=sum(int(r["identified"]) for r in o if r["source"]=="donor")
            pre=total(orig,"pre_gt_or_new_touched_gt");post=total(orig,"post_gt_or_touched_gt")
            arr.append(dict(name=name,range_m=dist,original_identified=n,added_identified=k,original_identified_per_scan=n/scans,donor_per_scan=k/scans,donor_fraction_of_identified=k/(n+k) if n else None,original_points=total(orig,"points"),added_points=total(don,"points"),original_points_without_id=total(orig,"id_zero_points"),pre_gt=pre,after_gt=post,net_gt=post-pre,touched_gt=total(don,"post_gt_or_touched_gt"),new_observed_with_gt=total(don,"pre_gt_or_new_touched_gt"),pre_gt_per_scan=pre/scans,post_gt_per_scan=post/scans,original_semantic_points_per_winning_cell=total(orig,"points")/pre if pre else None))
    for d in ("all","0_15","15_30","30_51.2"):
        rr=[r for r in arr if r["range_m"]==d]
        for r in rr:
            for field in ("pre_gt","after_gt"):r[field+"_share_valid"]=r[field]/sum(q[field] for q in rr)
    table("class_population_summary.csv",arr)
    h=list(rows(OUT/"epoch_metrics.csv"));p={(r['experiment'],r['epoch']):r for r in h};rs=[]
    for g in [r for r in h if r["experiment"]=="E1g"]:
        f=p["E1f",g["epoch"]]
        out={"epoch":g["epoch"]}
        for key in ["validation_miou","validation_acc","cp9","small7",*NAMES[1:]]:
            out["g_"+key]=g[key];out["f_"+key]=f[key];out["delta_pp_"+key]=100*(float(g[key])-float(f[key]))
        rs.append(out)
    table("e1g_vs_e1f_matched.csv",rs)
if __name__=="__main__":main()

