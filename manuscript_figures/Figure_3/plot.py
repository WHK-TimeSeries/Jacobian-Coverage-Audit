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
    "axes.titleweight":"bold", "text.color":gray, "axes.labelcolor":gray,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":gray,
    "axes.linewidth":.65, "xtick.color":gray, "ytick.color":gray, "xtick.labelsize":7.6,
    "ytick.labelsize":7.6, "pdf.fonttype":42, "svg.fonttype":"none", "legend.frameon":False})
fig, ax = plt.subplots(2, 3, figsize=(7.45,4.43))
for a in ax.flat:
    a.grid(axis="y", color="#DDE3E6", lw=.58)
    a.set_axisbelow(True)
    a.tick_params(length=2.6, width=.65)
    a.margins(y=.14, x=.08)

def paired(a, vectors, labels, colors, markers):
    m = np.array(vectors).T
    assert np.isfinite(m).all()
    x = np.arange(m.shape[1])
    a.plot(x, m.T, color="#CAD3D9", lw=.62, zorder=1)
    for i, (col, mk) in enumerate(zip(colors, markers)):
        vals = m[:,i]
        a.scatter(np.full(len(vals),i), vals, s=12, marker=mk, fc="white", ec=col, lw=.65)
        a.errorbar(i, vals.mean(), vals.std(ddof=0), fmt=mk, c=col, mec="white",
                   mew=.65, ms=5.9, capsize=2.4, lw=1, zorder=4)
    a.set_xticks(x, labels)
    a.set_xlim(-.25,len(x)-.75)

def trend(a, vals, color, marker, label, shift=0, individual=False):
    vals = np.array(vals)
    assert np.isfinite(vals).all()
    x = np.arange(len(vals))+shift
    if individual:
        a.scatter(np.repeat(x, vals.shape[1]), vals.flatten(), s=8, fc="white", ec=color, lw=.55, marker=marker)
    a.plot(x, vals.mean(1), color=color, marker=marker, label=label, ms=4.7,
           mec="white", mew=.55, lw=1.35, zorder=5)

fig.subplots_adjust(left=.067, right=.985, top=.87, bottom=.105, wspace=.39, hspace=.56)
for a,letter,head in zip(ax[0], "abc", ["Auxiliary capacity","Graph and coefficient fidelity","Fixed-target interventions"]):
    a.text(-.22,1.32,letter,transform=a.transAxes,size=10.5,weight="bold")
    a.text(.51,1.32,head,ha="center",transform=a.transAxes,size=9.3,weight="bold")
methods = ["baseline_jrngc"] + [f"concat_dcond_{i}" for i in [1,2,4,8,16]]
assert df.groupby("method").size().eq(5).all()
def val(s):
    return np.array([df.loc[df.method==m].sort_values("data_seed")[s] for m in methods])

a,b = ax[:,0]
trend(a,val("train_mse")*1000,blue,"o","Train")
trend(a,val("test_mse")*1000,rust,"D","Held out")
a.set_title(r"One-step MSE ($\times 10^{-3}$)")
a.legend(ncol=2,loc="upper left",fontsize=7.4,handlelength=1.3,handletextpad=.45,columnspacing=1)
a.set_ylim(0,47)
a.set_yticks([0,10,20,30,40])
trend(b,val("test_partial_auroc"),rust,"D","Partial")
trend(b,val("test_total_auroc"),teal,"o","Total")
b.set_title("Held-out AUROC")
b.legend(loc="lower left", fontsize=7.4,ncol=2,handlelength=1.3,handletextpad=.45,columnspacing=.9)
b.set_ylim(.24, .94)
for aa in (a,b):
    aa.set_xticks(range(6),["0","1","2","4","8","16"])
    aa.set_xlabel(r"Auxiliary dimension $d_{\rm cond}$",labelpad=2)
f = pd.read_csv(data/"coefficient_replication.csv")
for aa,col,ttl in zip(ax[:,1], ["auroc","coefficient_r"],["Training AUROC","Lag-1 coefficient correlation"]):
    paired(aa,[f[m+"_"+col] for m in ("baseline","concat_partial","concat_total")],
           ["Baseline","Concat\npartial","Concat\ntotal"],[blue,rust,teal],["s","o","D"])
    aa.set_title(ttl)
i = pd.read_csv(data/"fixed_target_interventions.csv")
for aa,cond in zip(ax[:,2],["mask","shuffle"]):
    c=i[i.condition==cond]
    paired(aa,[c.raw_history_delta, c.auxiliary_delta],["Raw history","Auxiliary"],[blue,rust],["o","D"])
    aa.set_title(cond.capitalize()+r" ($\Delta$MSE)")
    aa.set_ylim(-.08,3.35)
    aa.set_yticks(range(4))

fig.canvas.draw()
for a in ax.flat:
    assert a.get_ylim()[0] <= a.dataLim.ymin+1e-7 and a.get_ylim()[1] >= a.dataLim.ymax-1e-7, (a.get_title(),a.get_ylim(),a.dataLim)
for ext in ("pdf","svg","png"):
    fig.savefig(out/(out.name+"."+ext), dpi=1200 if ext == "png" else 600, bbox_inches="tight", pad_inches=.045)
plt.close(fig)
