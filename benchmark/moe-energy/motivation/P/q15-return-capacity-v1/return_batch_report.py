"""Plot return latency and GPU energy with and without pre-arrival SSD reads."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

R=Path(__file__).resolve().parent/"results"
cells=defaultdict(dict)
for job in sys.argv[1:]:
    guard=json.loads((R/f"matrix-guard-{job}.json").read_text())
    assert guard["valid"]
    for line in (R/f"return-batch-{job}/windows.jsonl").read_text().splitlines():
        w=json.loads(line);key=tuple(w[z] for z in ("history","batch","route","ratio"))
        assert w["epoch"] not in cells[key] and w["cos"]>.999
        cells[key][w["epoch"]]=w
rows=[]
for (h,b,rt,f),vs in sorted(cells.items()):
    assert set(vs)=={0,1}
    v=list(vs.values());a=[1000*mean(z["ttft"]) for z in v];p=[1000*mean(z["prefetch"]) for z in v]
    e=[z["J"]/z["count"] for z in v]
    rows.append(dict(history=h,batch=b,route=rt,pct=100*f,ttft_ms=mean(a),pre_ms=mean(p),total_ms=mean(a)+mean(p),
        J_batch=mean(e),J_request=mean(e)/b,round0_ms=a[0],round1_ms=a[1],round0_J=e[0],round1_J=e[1],
        reference_matches=min(z["ref_matches"] for z in v),reference_cos_min=min(z["ref_cos"] for z in v),
        ssd_MiB=mean(z["ssd_bytes"]/z["count"]/2**20 for z in v)))
stem="return-batch-"+"-".join(sys.argv[1:])
with (R/(stem+".csv")).open("w",newline="") as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with PdfPages(R/(stem+".pdf")) as pdf:
    for h in sorted({r["history"] for r in rows}):
        batches=sorted({r["batch"] for r in rows if r["history"]==h})
        fig,axes=plt.subplots(len(batches),3,figsize=(11,2.5*len(batches)+.8),squeeze=False,layout="constrained")
        fig.suptitle(f"Qwen1.5-MoE-A2.7B-Chat | TP1 | {h:,} history + 1,024 new tokens per batch")
        for i,b in enumerate(batches):
            for j,(key,title) in enumerate([("ttft_ms","Arrival to first tokens (ms)"),("total_ms","Including prefetch (ms)"),("J_batch","GPU energy (J/batch)")]):
                ax=axes[i,j]
                for route,label,col in [("cpu","CPU resident","#13746d"),("prefetch","SSD prefetched","#bc7120"),("cold","SSD on demand","#324e96")]:
                    v=[r for r in rows if (r["batch"],r["history"],r["route"])==(b,h,route)]
                    assert len(v)==5
                    ax.plot([r["pct"] for r in v],[r[key] for r in v],"o-",c=col,label=label,ms=3)
                if i==0:ax.set_title(title)
                if not j:ax.set_ylabel(f"{b} x {h//b:,} history")
                if i==len(batches)-1:ax.set_xlabel("Recomputed history (%)")
                ax.grid(alpha=.2)
            axes[i,-1].legend(fontsize=7,frameon=False)
        pdf.savefig(fig);plt.close(fig)
print("Points",len(rows),"windows",2*len(rows),"batches",sum(z["count"] for v in cells.values() for z in v.values()))
for (h,b,rt) in sorted({(r["history"],r["batch"],r["route"]) for r in rows}):
    v=[r for r in rows if (r["history"],r["batch"],r["route"])==(h,b,rt)]
    base=v[0];best=min(v,key=lambda r:r["ttft_ms"]);e=min(v,key=lambda r:r["J_batch"])
    print(h,b,rt,"base/best/pct/baseJ/bestJ/lowestJpct/basepre:",*[round(x,1) for x in (base["ttft_ms"],best["ttft_ms"],best["pct"],base["J_batch"],best["J_batch"],e["pct"],base["pre_ms"])])
