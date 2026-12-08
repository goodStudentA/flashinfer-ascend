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
assert all(int(r["B_sequences"]) <= int(r["T_total"]) for r in rows)
lookup={(int(r["T_total"]),int(r["B_sequences"]),int(r["Q_heads"]),int(r["S2"])):r for r in rows}
s2=(1024,2048,4096,7168,12288,65536,131072,262144,524288,1048576)
labels=("1K","2K","4K","7K","12K","64K","128K","256K","512K","1M")
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
for b in (1,32,64):
    fig,axes=plt.subplots(3,3,figsize=(14,10),constrained_layout=True)
    for i,t in enumerate((32,48,64)):
        for j,h in enumerate((6,12,96)):
            ax=axes[i,j]
            if b > t:
                ax.set_facecolor("#e0e0e0")
                ax.text(.5,.5,"B > T\nOutside model domain",ha="center",va="center",transform=ax.transAxes)
                ax.set_title(f"T={t}, Q heads={h}")
                ax.set_xticks([]);ax.set_yticks([])
                continue
            values=[lookup[t,b,h,s] for s in s2]
            for key,label,color in (("candidate_us","Source QSFA","#167c80"),("v2_us","vLLM Ascend V2","#c78329")):
                ax.plot(range(10),[float(r[key]) for r in values],label=label,color=color,marker="o",markersize=3)
            ax.set_title(f"T={t}, Q heads={h}")
            ax.set_xticks(range(10),labels,rotation=45)
            ax.grid(alpha=.2)
            if j==0: ax.set_ylabel("Complete interface latency (us)")
            if i==2: ax.set_xlabel("S2")
    axes[0 if b<=32 else 1 if b<=48 else 2,0].legend(fontsize=8)
    fig.suptitle(f"Original source measurement | B={b}, B<=T model only, return softmax ON | 100 raw paired samples\nNot migrated-package performance; T=batch total query tokens",fontsize=13)
    fig.savefig(out/f"latency-B{b}.png",dpi=145)
    plt.close(fig)
fig,axes=plt.subplots(3,3,figsize=(16,10),constrained_layout=True)
for i,t in enumerate((32,48,64)):
    for j,h in enumerate((6,12,96)):
        ax=axes[i,j]
        matrix=np.array([[float(lookup[t,b,h,s]["V2_over_candidate"]) if b<=t else np.nan for b in range(1,65)] for s in s2])
        cmap=plt.colormaps["RdYlGn"].copy();cmap.set_bad("#e0e0e0")
        im=ax.imshow(np.log2(matrix),origin="lower",aspect="auto",vmin=-1,vmax=1,cmap=cmap,interpolation="nearest")
        ax.set_title(f"T={t}, Q heads={h}")
        ax.set_xticks((0,7,15,23,31,39,47,55,63),("1","8","16","24","32","40","48","56","64"))
        ax.set_yticks(range(10),labels)
        if i==2: ax.set_xlabel("B (actual sequences)")
        if j==0: ax.set_ylabel("S2")
bar=fig.colorbar(im,ax=axes,shrink=.75,ticks=(-1,0,1),extend="both")
bar.ax.set_yticklabels(("0.5","1","2"))
bar.set_label("V2 mean latency / source QSFA mean latency")
fig.suptitle("Original source | all 4320 B<=T primary non-DCP model cases | return softmax ON\nGray=B>T outside model domain | 100 paired interface samples; migrated package not device-validated",fontsize=13)
fig.savefig(out/"coverage.png",dpi=145)
plt.close(fig)
device=read("source_device_utilization.csv")
assert all(int(r["B_sequences"]) <= int(r["T_total"]) for r in device)
lu={(int(r["T_total"]),int(r["B_sequences"]),int(r["Q_heads"]),int(r["S2"])):r for r in device}
fig,axes=plt.subplots(3,3,figsize=(14,10),constrained_layout=True)
for i,t in enumerate((32,48,64)):
    for j,h in enumerate((6,12,96)):
        ax=axes[i,j]
        if 64 > t:
            ax.set_facecolor("#e0e0e0")
            ax.text(.5,.5,"B > T\nOutside model domain",ha="center",va="center",transform=ax.transAxes)
            ax.set_title(f"T={t}, Q heads={h}")
            ax.set_xticks([]);ax.set_yticks([])
            continue
        values=[lu[t,64,h,s] for s in s2]
        for metric,color in (("MFU","#167c80"),("MBU","#c78329")):
            ax.errorbar(range(10),[float(r[metric]) for r in values],yerr=[float(r[metric+"_std"]) for r in values],label=metric,color=color,marker="o",markersize=3,capsize=2)
        ax.axhline(80,color="#b74444",linestyle="--",linewidth=1,label="80% target")
        ax.set_title(f"T={t}, Q heads={h}")
        ax.set_ylim(0,100)
        ax.set_xticks(range(10),labels,rotation=45)
        ax.grid(alpha=.2)
        if j==0: ax.set_ylabel("Utilization (%)")
axes[2,0].legend(fontsize=8)
fig.suptitle("Original source | B=64, B<=T model only | actual all-core/all-stage msopprof counters\n4 raw hot calls; 432 TFLOP/s, 4000 GB/s | MBU uses reported main-memory bytes",fontsize=12)
fig.savefig(out/"utilization-B64.png",dpi=145)
plt.close(fig)


# Focused comparison requested for the model T32/B8/QN96.
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = out / "non_dcp_latency.csv"
with source.open(encoding="utf-8", newline="") as f:
    rows = sorted((r for r in csv.DictReader(f) if (int(r["T_total"]), int(r["B_sequences"]), int(r["Q_heads"])) == (32, 8, 96)), key=lambda r: int(r["S2"]))
assert [int(r["S2"]) for r in rows] == [1024,2048,4096,7168,12288,65536,131072,262144,524288,1048576]
out.mkdir(parents=True, exist_ok=True)
with (out / "latency-T32-B8-QN96.csv").open("w", encoding="utf-8", newline="") as f:
    writer=csv.DictWriter(f, fieldnames=("S2", "candidate_us", "v2_us", "V2_over_candidate"))
    writer.writeheader()
    writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False})
fig, ax = plt.subplots(figsize=(10, 5.5))
x = list(range(10))
for key, label, color, marker, offset in (("candidate_us", "QSFA (original source)", "#167c80", "o", -16), ("v2_us", "vLLM Ascend V2", "#c78329", "s", 8)):
    values = [float(r[key]) for r in rows]
    ax.plot(x, values, label=label, color=color, marker=marker, linewidth=2, markersize=5)
    for index, value in enumerate(values):
        ax.annotate(f"{value:.1f}", (index, value), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=8, color=color)
ax.set_xticks(x, ("1K", "2K", "4K", "7K", "12K", "64K", "128K", "256K", "512K", "1M"))
ax.set_xlabel("S2 (sampled lengths, equally spaced categories)")
ax.set_ylabel("Complete interface latency (us)")
ax.set_ylim(60, 235)
ax.grid(axis="y", alpha=.2)
ax.legend(loc="upper left", frameon=False)
ax.set_title("T=32 total query tokens | B=8 sequences | Q heads=96\nNon-DCP, return softmax ON", pad=14)
fig.text(.5,.025,"100 paired samples per shape; arithmetic mean, no outlier trimming.\nOriginal source measurement; migrated package performance not verified. Valid indices limited by causal visibility.", ha="center", fontsize=9, color="#555555")
fig.tight_layout(rect=(0,.09,1,1))
fig.savefig(out / "latency-T32-B8-QN96.png", dpi=180)
fig.savefig(out / "latency-T32-B8-QN96.svg")
svg_path = out / "latency-T32-B8-QN96.svg"
svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
plt.close(fig)
print(out / "latency-T32-B8-QN96.png")
