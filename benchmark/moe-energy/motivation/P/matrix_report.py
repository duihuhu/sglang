"""Audit complete pairs, report across all TP ranks and produce per-workload curves."""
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

def save(name,rows):
    with (R/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def report(jobs,snapshot=False,live=False):
    groups=defaultdict(dict);requests=0
    chain=[]
    for job in jobs:
        parent=R/f"matrix-{job}/parent-job"
        if parent.exists():chain.append((parent.read_text().strip(),True))
        chain.append((job,False))
    assert len({j for j,_ in chain})==len(chain)
    for job,resumed in chain:
        lines=(R/f"matrix-{job}/windows.jsonl").read_bytes().splitlines(keepends=True)
        lines=[line for line in lines if line.endswith(b"\n")]
        audit=R/f"matrix-guard-{job}.json"
        if live and not audit.exists():
            if not lines:continue
            guard={"uuids":json.loads(lines[0])["uuids"]}
        else:
            guard=json.loads(audit.read_text())
            assert guard["valid"] or ((snapshot or resumed) and guard["no_foreign"] and guard["samples"]>1)
        for line in lines:
            w=json.loads(line);ds,n,k,route,tp=(w[z] for z in ("ds","n","k","route","tp"))
            count=w["count"];zs=w["ranks"];requests+=count
            assert len(zs)==tp==len(w["gpu_J"]) and set(w["uuids"])==set(guard["uuids"])
            size=w["rank_block_bytes"];physical=(n-k)*size*tp
            assert all(z["b"]==((n-k)*size*count if route=="nvme" else 0) and z.get("oracle_cos",1)>.999 for z in zs)
            assert all(len(z["t"])==count for z in zs)
            v={key:1000*mean(max(z[key][i] for z in zs) for i in range(count)) for key in ("t","c","r")}
            v.update(J=sum(w["gpu_J"])/count,input=w["input"],row=w["row"],physical=physical,
                     parity=all(z["tok"]==z.get("ref",z["tok"]) and z["cos"]>.999 for z in zs),
                     token_match=all(z["tok"]==z.get("ref",z["tok"]) for z in zs),cos_min=min(z["cos"] for z in zs))
            cell=groups[ds,n,route,tp,k];assert w["epoch"] not in cell
            cell[w["epoch"]]=v
    expected=lambda n:{round(n*f) for f in (0,.0625,.125,.25,.375,.5,.75,1)}
    if snapshot:
        complete={key[:4] for key in groups if all(set(groups.get((*key[:4],k),{}))=={0,1}
                  for k in expected(key[1]))}
        groups={key:v for key,v in groups.items() if key[:4] in complete}
        if not groups:
            print("No complete two-round curves");return
    else:
        assert len(groups)==368 and len({key[:4] for key in groups})==48
    rows=[];wins=[]
    for (ds,n,route,tp,k),v in sorted(groups.items()):
        assert set(v)=={0,1}
        av=lambda key:mean(z[key] for z in v.values())
        base=groups[ds,n,route,tp,0]
        rows.append(dict(ds=ds,row=v[0]["row"],input=v[0]["input"],n=n,route=route,tp=tp,k=k,pct=100*k/n,
                         exact_token=all(z["token_match"] for z in v.values()),ref_cos_min=min(z["cos_min"] for z in v.values()),
                         ref_ok=all(z["parity"] for z in v.values()),read_MiB=v[0]["physical"]/2**20,ttft_ms=av("t"),gpu_J=av("J"),compute_ms=av("c"),
                         restore_ms=av("r"),round0_ms=v[0]["t"],round1_ms=v[1]["t"],
                         round0_J=v[0]["J"],round1_J=v[1]["J"],
                         saved0_ms=base[0]["t"]-v[0]["t"],saved1_ms=base[1]["t"]-v[1]["t"]))
    sets=defaultdict(list)
    for r in rows:sets[r["ds"],r["n"],r["route"],r["tp"]].append(r)
    for (ds,n,route,tp),rs in sorted(sets.items()):
        assert {r["k"] for r in rs}=={round(n*f) for f in (0,.0625,.125,.25,.375,.5,.75,1)}
        eligible=[r for r in rs if r["ref_ok"]]
        b=next(r for r in rs if r["k"]==0); t=min(eligible,key=lambda r:r["ttft_ms"]);e=min(eligible,key=lambda r:r["gpu_J"])
        wins.append(dict(ds=ds,n=n,route=route,tp=tp,k_fast=t["k"],k_low_energy=e["k"],
                         full_ms=b["ttft_ms"],fast_ms=t["ttft_ms"],speedup_pct=100*(1-t["ttft_ms"]/b["ttft_ms"]),
                         full_J=b["gpu_J"],fast_J=t["gpu_J"],min_J=e["gpu_J"],
                         repeats_agree=all(t[f"round{i}_ms"]==min(r[f"round{i}_ms"] for r in eligible) for i in (0,1))))
    prefix="matrix-snapshot-"+"-".join(jobs) if snapshot else "matrix"
    if live:prefix="matrix-live-"+"-".join(jobs)
    save(prefix+"-points.csv",rows);save(prefix+"-optima.csv",wins)
    with PdfPages(R/(prefix+"-curves.pdf")) as pdf:
        for ds,n in sorted({(r["ds"],r["n"]) for r in rows}):
            fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex=True)
            fig.suptitle(f"{ds.title()} | {n*512:,} cached tokens | Qwen3-30B-A3B"
                         + ("\nPreliminary: final GPU process audit pending" if live else ""))
            for col,route in enumerate(("cpu","nvme")):
                for tp,color in ((1,"#165d91"),(2,"#be542b"),(4,"#277c58"),(8,"#653e88")):
                    seq=sets.get((ds,n,route,tp),[])
                    if not seq:continue
                    for a,metric in enumerate(("ttft_ms","gpu_J")):
                        ax=axes[a,col];ax.plot([r["pct"] for r in seq],[r[metric] for r in seq],"o-",ms=3,color=color,label=f"TP{tp}")
                        for r in seq:
                            if not r["ref_ok"]:ax.plot(r["pct"],r[metric],marker="x",color="black",ms=8)
                        best=min((r for r in seq if r["ref_ok"]),key=lambda r:r[metric]);ax.plot(best["pct"],best[metric],marker="*",color=color,ms=11)
                axes[0,col].set_title("Pinned host to GPU" if col==0 else "NVMe to host to GPU")
                axes[0,col].legend(frameon=False);axes[1,col].set_xlabel("Recomputed share of matched prefix (%)")
            axes[0,0].set_ylabel("Time to first token (ms)");axes[1,0].set_ylabel("All GPUs (J/request)")
            for ax in axes.flat:ax.grid(axis="y",alpha=.2)
            pdf.savefig(fig);plt.close(fig)
    print("curves",len(sets),"points",len(rows),"requests",requests,flush=True)
if __name__=="__main__":
    live="--live" in sys.argv
    report([x for x in sys.argv[1:] if x not in ("--live","--snapshot")],"--snapshot" in sys.argv or live,live)
