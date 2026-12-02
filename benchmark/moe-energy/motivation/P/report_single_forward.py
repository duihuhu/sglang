import csv
import json
import sys
from pathlib import Path
from statistics import mean,median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent/"results"
job=sys.argv[1]
guard=[json.loads(line) for line in (R/f"host-guard-{job}.jsonl").read_text().splitlines()]
assert guard[-1]["valid"] and guard[-1]["exit"]==0
raw=[json.loads(line) for line in (R/f"single-forward-{job}.jsonl").read_text().splitlines()]
cells={}
for w in raw:
    k=w["k"];a=w["samples"];key=(k,w["epoch"])
    assert key not in cells and w["uuid"]==guard[0]["uuid"] and w["read_bytes"]==len(a)*(31-k)*48*2**20
    cells[key]={name:mean(x[name+"_s"] for x in a)*1000 for name in ("compute","read","io","join","total")}
    cells[key]["gpu_J"]=w["gpu_J"]/len(a)
ks=[0,4,6,7,8,9,10,12]
assert len(cells)==len(ks)*5
rows=[]
for k in ks:
    a=[cells[k,e] for e in range(5)]
    vals={name:median(w[name] for w in a) for name in a[0]}
    gains=[cells[0,e]["total"]-v["total"] for e,v in enumerate(a)]
    rows.append(dict(k=k,pct=100*k/31,**vals,paired_min_ms=min(gains),paired_max_ms=max(gains)))
with (R/f"single-summary-{job}.csv").open("w",newline="") as o:
    w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
x=[v["pct"] for v in rows]
for key,title,color in [("compute","Prefix recompute","#a0492b"),("read","SSD to GPU","#216599")]:
    a.plot(x,[v[key] for v in rows],"o-",label=title,color=color)
a.legend(frameon=False)
b.plot(x,[v["total"] for v in rows],"o-",color="#216599")
c=b.twinx();c.plot(x,[v["gpu_J"] for v in rows],"s--",color="#a0492b")
b.set_ylabel("Time to first token (ms)",color="#216599");c.set_ylabel("GPU energy (J/request)",color="#a0492b")
a.set_ylabel("Elapsed time (ms)")
for ax in [a,b]:ax.set_xlabel("Recomputed share of matched prefix (%)");ax.grid(axis="y",alpha=.2)
fig.savefig(R/f"single-forward-{job}.pdf")
print("requests",sum(len(w["samples"]) for w in raw))
for e in range(5):print("round winner",min(ks,key=lambda k:cells[k,e]["total"]))
