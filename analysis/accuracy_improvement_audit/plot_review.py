from audit_common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    data=list(rows(OUT/"epoch_metrics.csv"))
    def curve(ax,run,key,name,color,scale=1,style="-"):
        q=[r for r in data if r["experiment"]==run and int(r["epoch"])<=30 and r.get(key)]
        ax.plot([int(r["epoch"]) for r in q],[scale*float(r[key]) for r in q],style,label=name,color=color,lw=1.7)
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for k,col in [("8ch","#1a1a1a"),("E1c","#2276a9"),("E1e","#228760"),("E1f","#ac776b"),("E1g","#a32566")]:
        curve(a,k,"validation_miou",k,col,100)
    a.set(xlabel="Epoch (zero-based)",ylabel="Sequence 08 BEV mIoU (%)",title="Same-epoch validation",xlim=(0,30))
    for field,n,col,sty in [("training_loss","Train, scheduled","#186e7b","-"),("training_components_fixed_weight_total","Train, fixed","#186e7b","--"),("validation_loss","Validation, scheduled","#a32566","-"),("validation_components_fixed_weight_total","Validation, fixed","#a32566","--")]:
        curve(b,"E1g",field,n,col,style=sty)
    b.axvspan(10,25,color="grey",alpha=.10);b.set(xlim=(0,30),xlabel="Epoch (shading: aux decay)",ylabel="Loss",title="E.1g: changing the loss weights matters")
    for ax in (a,b):ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=150);plt.close(fig)
if __name__=="__main__":main()

