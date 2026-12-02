import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent/"results"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("job")
    job=parser.parse_args().job
    records=[json.loads(line) for line in (R/f"ratio-energy-{job}.jsonl").read_text().splitlines()]
    groups=defaultdict(list)
    for row in records:groups[row["ds"],row["k"],row["mode"]].append(row)
    assert len(groups)==32 and all({x["epoch"] for x in rows}=={0,1,2} for rows in groups.values())
    summary=[]
    for (ds,k,mode),rows in sorted(groups.items()):
        x=dict(dataset=ds,blocks_recomputed=k,ratio_pct=100*k/31,mode=mode,
               requests=sum(r["repeats"] for r in rows),seconds=sum(r["window_s"] for r in rows),
               read_MiB=(31-k)*48,cosine_min=min(r["cos"] for r in rows))
        metrics=dict(ttft_ms=[1000*mean(r["times_s"]) for r in rows],
                     gpu_J=[r["gpu_J"]/r["repeats"] for r in rows])
        for zone in rows[0]["shared_rapl_J"]:
            metrics["shared_"+zone+"_J"]=[r["shared_rapl_J"][zone]/r["repeats"] for r in rows]
        for name,vals in metrics.items():
            x[name]=median(vals);x[name+"_min"]=min(vals);x[name+"_max"]=max(vals)
        summary.append(x)
    with (R/f"ratio-summary-{job}.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    paired=[]
    for (ds,k,mode),items in sorted(groups.items()):
        if mode!="parallel":continue
        for reference,grp in (("serial",groups[ds,k,"serial"]),("load",groups[ds,0,"load"])):
            ref={r["epoch"]:r for r in grp}
            for r in items:
                b=ref[r["epoch"]];rt=mean(r["times_s"]);bt=mean(b["times_s"])
                re=r["gpu_J"]/r["repeats"];be=b["gpu_J"]/b["repeats"]
                paired.append(dict(dataset=ds,k=k,epoch=r["epoch"],reference=reference,
                    saved_ms=(bt-rt)*1000,saved_pct=100*(bt-rt)/bt,extra_gpu_J=re-be))
    with (R/f"ratio-paired-{job}.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
    for zoom in (False,True):
        fig,axs=plt.subplots(2,2,figsize=(9,6),layout="constrained",sharex=True)
        for col,ds in enumerate(("conversation","toolagent")):
            for row,key in enumerate(("ttft_ms","gpu_J")):
                ax=axs[row,col]
                for typ,color in (("serial","#ac5523"),("parallel","#126b94")):
                    vals=sorted((x for x in summary if x["dataset"]==ds and x["mode"] in ("load",typ,"recompute")
                                 and (not zoom or x["blocks_recomputed"]<=4)),key=lambda x:x["ratio_pct"])
                    x=[v["ratio_pct"] for v in vals];y=[v[key] for v in vals]
                    ax.plot(x,y,"o-",ms=4,color=color,label=typ.title())
                    ax.fill_between(x,[v[key+"_min"] for v in vals],[v[key+"_max"] for v in vals],alpha=.12,color=color)
                ax.axhline(y[0],ls=":",color="#596474",lw=1,label="Full load")
                if row==0:ax.set_title("Conversation #7343" if col==0 else "ToolAgent #1554")
                if col==0:ax.set_ylabel("Time to first token (ms)" if row==0 else "GPU energy (J/request)")
                if row==1:ax.set_xlabel("Recomputed share of matched prefix (%)")
                ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.2)
        axs[0,0].legend(frameon=False)
        stem=f"ratio-curves-{job}"+("-zoom" if zoom else "")
        for ext in ("png","pdf"):fig.savefig(R/f"{stem}.{ext}",dpi=165)
        plt.close(fig)

if __name__=="__main__":main()
