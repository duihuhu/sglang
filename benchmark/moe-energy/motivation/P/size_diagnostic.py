"""Guard-validated, round-paired split timings for the original and expanded inputs."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent/"results"
def read(path):return [json.loads(x) for x in path.read_text().splitlines()]
def run(jobs):
    rows=[];details=[];checks={}
    for jid in jobs:
        guard=read(R/f"host-guard-{jid}.jsonl");check=guard[-1];samples=guard[1:-1]
        assert check["valid"] and check["exit"]==0 and not any(s[2] for s in samples)
        parsed=read(R/f"ratio-energy-{jid}.jsonl")
        assert all(x["gpu_uuid"]==guard[0]["uuid"] for x in parsed)
        checks[jid]=dict(uuid=guard[0]["uuid"],index=guard[0]["index"],samples=len(samples),
                         largest_gap_s=max(b[0]-a[0] for a,b in zip(samples,samples[1:])),
                         requests=sum(x["repeats"] for x in parsed),windows=len(parsed))
        groups=defaultdict(dict)
        for x in parsed:
            n=x["N"];k=x["k"];reps=x["repeats"]
            assert x["read_bytes"]==reps*(n-k)*48*2**20
            means=[1000*mean(a) for a in zip(*x["stages_s"])]
            val=dict(ttft_ms=1000*mean(x["times_s"]),gpu_J=x["gpu_J"]/reps)
            val.update(zip(["fs_ms","h2d_ms","prefix_compute_ms","overlap_ms","suffix_ms"],means))
            groups[(x["ds"],k,x["mode"])][x["epoch"]]=val
        assert len(groups)==(32 if n==31 else 18)
        for (ds,k,mode),windows in groups.items():
            assert set(windows)=={0,1,2}
            ref=groups[ds,0,"load"]
            row=dict(job=jid,ds=ds,N=n,k=k,mode=mode,pct=100*k/n,read_MiB=48*(n-k))
            for metric in windows[0]:
                row[metric]=median(w[metric] for w in windows.values())
            saved=[ref[e]["ttft_ms"]-w["ttft_ms"] for e,w in sorted(windows.items())]
            row.update(delta_median_ms=median(saved),delta_min_ms=min(saved),delta_max_ms=max(saved))
            rows.append(row)
            for e,w in sorted(windows.items()):details.append(dict(job=jid,ds=ds,N=n,k=k,mode=mode,epoch=e,**w))
    rows.sort(key=lambda r:(r["N"],r["ds"],r["k"],r["mode"]))
    for name,data in (("size-diagnostic",rows),("size-windows",details)):
        with (R/f"{name}.csv").open("w",newline="") as out:
            wr=csv.DictWriter(out,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    (R/"size-guard-summary.json").write_text(json.dumps(checks,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for col,ds in enumerate(["conversation","toolagent"]):
        for n,style,colr in [(31,"-o","#12789b"),(63,"-s","#bf632f")]:
            rr=[r for r in rows if r["ds"]==ds and r["N"]==n and r["mode"] in ("load","parallel") and r["k"]<=8]
            for i,(key,ylabel) in enumerate([("delta_median_ms","Time saved vs. full load (ms)"),("gpu_J","GPU energy (J/request)")]):
                ax=axes[i,col];ax.plot([r["k"] for r in rr],[r[key] for r in rr],style,color=colr,label=f"{n} matched blocks")
                if i==0:ax.fill_between([r["k"] for r in rr],[r["delta_min_ms"] for r in rr],[r["delta_max_ms"] for r in rr],color=colr,alpha=.15)
                if col==0:ax.set_ylabel(ylabel)
                if i==1:ax.set_xlabel("Recomputed blocks (512 tokens/block)")
        axes[0,col].set_title(ds.title());axes[0,col].axhline(0,color=".4",linewidth=.8)
    axes[0,0].legend()
    for ax in axes.flat:ax.grid(axis="y",alpha=.18)
    for ext in ("pdf","png"):fig.savefig(R/f"size-comparison.{ext}",dpi=170)
if __name__=="__main__":run(sys.argv[1:])
