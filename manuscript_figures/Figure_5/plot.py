"""Rebuild the manuscript panels from the adjacent recorded data."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
data = out / "data"
df = pd.read_csv(data / "matched.csv")
blue, rust, teal, gray = "#406C9A", "#AF523D", "#287C73", "#36434C"
mpl.rcParams.update({"font.family":"Arial", "font.size":8.2, "axes.titlesize":9.1,
    "axes.titleweight":"bold", "text.color":gray, "axes.labelcolor":gray, "axes.labelsize":7.0,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":gray,
    "axes.linewidth":.65, "xtick.color":gray, "ytick.color":gray, "xtick.labelsize":7.6,
    "ytick.labelsize":7.6, "pdf.fonttype":42, "svg.fonttype":"none", "legend.frameon":False})
fig, ax = plt.subplots(2, 3, figsize=(7.45,4.43))
for a in ax.flat:
    a.grid(axis="y", color="#DDE3E6", lw=.58)
    a.set_axisbelow(True)
    a.tick_params(length=2.6, width=.65)
    a.margins(y=.14, x=.08)

def trend(a, vals, color, marker, label, shift=0, individual=False):
    vals = np.array(vals)
    assert np.isfinite(vals).all()
    x = np.arange(len(vals))+shift
    if individual:
        a.scatter(np.repeat(x, vals.shape[1]), vals.flatten(), s=8, fc="white", ec=color, lw=.55, marker=marker)
    a.plot(x, vals.mean(1), color=color, marker=marker, label=label, ms=4.7,
           mec="white", mew=.55, lw=1.35, zorder=5)

fig.subplots_adjust(left=.063,right=.986,top=.86,bottom=.10,wspace=.34,hspace=.48)
labels = ["0.0003","0.001","0.003","0.01"]
methods = ["coverage_aligned_raw_chain:"+v for v in labels]
assert df.groupby(["method","data_seed"]).size().eq(2).all()
avg = df.groupby(["method","data_seed"]).mean(numeric_only=True)
ref = avg.loc["concat_x_only"]
def effects(period,metric):
    name = period+"_"+metric
    x = np.array([avg.loc[m][name] for m in methods])
    b = ref[name].values
    return (x/b-1)*100 if metric=="mse" else x-b
for j, name in enumerate(["total_auroc","total_auprc","total_coefficient_r"]):
    a = ax[0,j]
    for p,col,mk,tag,offset in [("train",blue,"o","Training",-.045),("test",teal,"D","Held out",.045)]:
        trend(a,effects(p,name),col,mk,tag,offset,True)
    a.axhline(0,color="#9EAAB0",ls=":",lw=.7)
    a.set_title(["ΔAUROC","ΔAUPRC","ΔCoefficient correlation"][j])
train = effects("train","mse")
test = effects("test","mse")
assert np.allclose(train.mean(1), [9.77,40.48,74.23,105.40],atol=.005)
assert np.allclose(test.mean(1), [-22.08,-35.60,-43.72,-53.06],atol=.005)
for j,(arr,threshold,ttl) in enumerate([(train,10,"Mean training MSE"),(train,20,"Worst training MSE"),(test,0,"Held-out MSE")]):
    a=ax[1,j]
    if j==1:
        a.plot(range(4),arr.max(1),color=blue, lw=1.35, marker="s",ms=4.4,mec="white",mew=.5)
        a.annotate("20.26%",(0,arr.max(1)[0]), xytext=(-4,23),textcoords="offset points",fontsize=7.6, color=blue,
                   arrowprops={"arrowstyle":"-", "color":blue, "lw":.6, "shrinkB":4})
    else:
        trend(a,arr,blue if j==0 else teal,"o" if j==0 else "D",ttl,0,True)
    if j<2:
        a.axhline(threshold,ls=(0,(4,2)), lw=.9,color=rust)
        a.text(3.1,threshold+5,str(threshold)+"% limit",ha="right",color=rust,fontsize=7.5)
        a.set_ylim(-3,137)
        a.set_yticks([0,40,80,120])
    else:
        a.axhline(0,color=gray,lw=.7)
    a.set_title(ttl+" change (%)")
    a.set_xlabel(r"Penalty strength $\lambda$",labelpad=3)
for aa,letter in zip(ax.flat, "abcdef"):
    aa.set_xticks(range(4),labels,fontsize=7.1)
    aa.set_xlim(-.32,3.29)
    aa.text(-.15,1.06,letter,transform=aa.transAxes,size=10,weight="bold")
fig.legend(*ax[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,fontsize=8.3)

fig.canvas.draw()
for a in ax.flat:
    assert a.get_ylim()[0] <= a.dataLim.ymin+1e-7 and a.get_ylim()[1] >= a.dataLim.ymax-1e-7, (a.get_title(),a.get_ylim(),a.dataLim)
for ext in ("pdf","svg","png"):
    fig.savefig(out/(out.name+"."+ext), dpi=1200 if ext == "png" else 600, bbox_inches="tight", pad_inches=.045)
plt.close(fig)
