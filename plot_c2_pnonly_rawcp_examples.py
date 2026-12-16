"""Visualize the first three natural (not forced) E.1c selections in the raw XY plane."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from lib.dataset.SemanticKitti_PointNet_BasicRawCopyPaste_E1c import SemanticKitti
from train_c2_pnonly_rawcp import PRE, config


def main():
    arch,data = config("cp3")
    ds = SemanticKitti("SemanticKitti",data,arch["raw_copy_paste"],True)
    examples = 0
    fig = Figure(figsize=(10,9),layout="constrained")
    FigureCanvasAgg(fig)
    axes=fig.subplots(3,2)
    for i in range(32):
        s=ds[i]
        if not s["placement"]:
            continue
        point=s["points"]
        keep=~s["paste_points"]
        # A crop around the first object makes small distant donors legible.
        center=point[s["packed"]>>16==s["placement"][0]["synthetic_instance_id"],:2].mean(0)
        window=np.max(np.abs(point[:,:2]-center),axis=1)<7.
        for j,title in enumerate(("Before", "After (pasted points in orange)")):
            ax=axes[examples,j]
            ax.scatter(*point[keep & window,:2].T,s=.5,c="#748591",linewidths=0)
            if j:
                ax.scatter(*point[~keep & window,:2].T,s=2,c="#de6b20",linewidths=0)
            ax.set(xlim=(center[0]-7,center[0]+7),ylim=(center[1]-7,center[1]+7),
                   aspect="equal",title=f"{s['scan_id']} | {title}",xlabel="x (m)",ylabel="y (m)")
        examples+=1
        if examples==3:
            break
    assert examples==3
    fig.savefig(PRE/"raw_xy_examples.png",dpi=150)


if __name__=="__main__":
    main()
