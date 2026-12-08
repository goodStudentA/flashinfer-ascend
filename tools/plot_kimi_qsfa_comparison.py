"""Render only recorded points; data collection is separate from visualization."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parents[1]/"docs/operators/kimi_qsfa_benchmark"
def read(name):
    with (out/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))
rows=read("non_dcp_latency.csv")
lookup={(int(r["T_total"]),int(r["B_sequences"]),int(r["Q_heads"]),int(r["S2"])):r for r in rows}
s2=(1024,2048,4096,7168,12288,65536,131072,262144,524288,1048576)
labels=("1K","2K","4K","7K","12K","64K","128K","256K","512K","1M")
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
for b in (1,32,64):
    fig,axes=plt.subplots(3,3,figsize=(14,10),constrained_layout=True)
    for i,t in enumerate((32,48,64)):
        for j,h in enumerate((6,12,96)):
            ax=axes[i,j]
            values=[lookup[t,b,h,s] for s in s2]
            for key,label,color in (("candidate_us","Source QSFA","#167c80"),("v2_us","vLLM Ascend V2","#c78329")):
                ax.plot(range(10),[float(r[key]) for r in values],label=label,color=color,marker="o",markersize=3)
            ax.set_title(f"T={t}, Q heads={h}")
            ax.set_xticks(range(10),labels,rotation=45)
            ax.grid(alpha=.2)
            if j==0: ax.set_ylabel("Complete interface latency (us)")
            if i==2: ax.set_xlabel("S2")
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f"Original source measurement | B={b}, return softmax ON | 100 raw paired samples\nNot migrated-package performance; T=batch total query tokens",fontsize=13)
    fig.savefig(out/f"latency-B{b}.png",dpi=145)
    plt.close(fig)
fig,axes=plt.subplots(3,3,figsize=(16,10),constrained_layout=True)
for i,t in enumerate((32,48,64)):
    for j,h in enumerate((6,12,96)):
        ax=axes[i,j]
        matrix=np.array([[float(lookup[t,b,h,s]["V2_over_candidate"]) for b in range(1,65)] for s in s2])
        im=ax.imshow(np.log2(matrix),origin="lower",aspect="auto",vmin=-1,vmax=1,cmap="RdYlGn",interpolation="nearest")
        ax.set_title(f"T={t}, Q heads={h}")
        ax.set_xticks((0,7,15,23,31,39,47,55,63),("1","8","16","24","32","40","48","56","64"))
        ax.set_yticks(range(10),labels)
        if i==2: ax.set_xlabel("B (actual sequences)")
        if j==0: ax.set_ylabel("S2")
bar=fig.colorbar(im,ax=axes,shrink=.75,ticks=(-1,0,1),extend="both")
bar.ax.set_yticklabels(("0.5","1","2"))
bar.set_label("V2 mean latency / source QSFA mean latency")
fig.suptitle("Original source | all 5760 primary non-DCP cases | return softmax ON\n100 paired interface samples; migrated package not device-validated",fontsize=13)
fig.savefig(out/"coverage.png",dpi=145)
plt.close(fig)
device=read("source_device_utilization.csv")
lu={(int(r["T_total"]),int(r["B_sequences"]),int(r["Q_heads"]),int(r["S2"])):r for r in device}
fig,axes=plt.subplots(3,3,figsize=(14,10),constrained_layout=True)
for i,t in enumerate((32,48,64)):
    for j,h in enumerate((6,12,96)):
        ax=axes[i,j]
        values=[lu[t,64,h,s] for s in s2]
        for metric,color in (("MFU","#167c80"),("MBU","#c78329")):
            ax.errorbar(range(10),[float(r[metric]) for r in values],yerr=[float(r[metric+"_std"]) for r in values],label=metric,color=color,marker="o",markersize=3,capsize=2)
        ax.axhline(80,color="#b74444",linestyle="--",linewidth=1,label="80% target")
        ax.set_title(f"T={t}, Q heads={h}")
        ax.set_ylim(0,100)
        ax.set_xticks(range(10),labels,rotation=45)
        ax.grid(alpha=.2)
        if j==0: ax.set_ylabel("Utilization (%)")
axes[0,0].legend(fontsize=8)
fig.suptitle("Original source | B=64 | actual all-core/all-stage msopprof counters\n4 raw hot calls; 432 TFLOP/s, 4000 GB/s | MBU uses reported main-memory bytes",fontsize=12)
fig.savefig(out/"utilization-B64.png",dpi=145)
plt.close(fig)
print("Rendered five source-bound figures from published CSV fields only")
