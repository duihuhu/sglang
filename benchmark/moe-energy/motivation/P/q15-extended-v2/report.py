"""Validate complete measurements before producing numeric summaries."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

r=Path(__file__).resolve().parent/"results"
def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def write(name,records):
    with (r/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

if __name__=="__main__":
    groups=defaultdict(list)
    for job in sys.argv[2:]:
        assert json.loads((r/f"matrix-guard-{job}.json").read_text())["valid"]
        rows=read(r/f"return-batch-{job}/windows.jsonl")
        assert len(rows)==114
        for z in rows:
            n=z["count"]
            assert len(z["ttft"])==n and z["cos"]>.999
            expected=0 if z["route"]=="cpu" else int(z["history"]*(1-z["ratio"]))*192*1024*n
            assert expected==z["ssd_bytes"]
            groups[z["seed"],z["history"],z["route"],z["ratio"]].append(z)
    points=[]
    for (seed,h,rt,f),pair in sorted(groups.items()):
        assert sorted(z["epoch"] for z in pair)==[0,1]
        ms=[1000*mean(z["ttft"]) for z in pair]
        jj=[z["J"]/z["count"] for z in pair]
        points.append(dict(seed=seed,history=h,route=rt,pct=f*100,ms=mean(ms),gpu_J=mean(jj),
                           round_ms_span=max(ms)-min(ms),round_J_span=max(jj)-min(jj),
                           ref_matches=min(z["ref_matches"] for z in pair),
                           ref_cos_min=min(z["ref_cos"] for z in pair)))
    assert len(points)==171
    write("recovery-by-input.csv",points)
    curves=defaultdict(list)
    for z in points:curves[z["history"],z["route"],z["pct"]].append(z)
    combined=[]
    for (h,rt,f),ls in sorted(curves.items()):
        assert len({z["seed"] for z in ls})==3
        ms=[z["ms"] for z in ls]; en=[z["gpu_J"] for z in ls]
        combined.append(dict(history=h,route=rt,pct=f,ms=mean(ms),min_seed_ms=min(ms),
                             max_seed_ms=max(ms),gpu_J=mean(en),min_seed_J=min(en),max_seed_J=max(en)))
    write("recovery-curves.csv",combined)
    cgroups=defaultdict(list)
    for z in read(r/f"capacity-{sys.argv[1]}.jsonl"):cgroups[z["sessions"],z["order"]].append(z)
    assert len(cgroups)==10
    caps=[]
    for (n,o),ls in sorted(cgroups.items()):
        assert sorted(z["session"] for z in ls)==list(range(n))
        tiers=[z["tiers"] or {} for z in ls]
        gpu,cpu,ssd=[sum(t.get(key,0) for t in tiers) for key in ("device","host","storage")]
        assert gpu+cpu+ssd==sum(z["cached"] for z in ls)
        caps.append(dict(sessions=n,order=o,returns=n,ssd_returns=sum(t.get("storage",0)>0 for t in tiers),
                         gpu_tokens=gpu,cpu_tokens=cpu,ssd_tokens=ssd,uncached_history=4096*n-gpu-cpu-ssd,
                         mean_return_ms=1000*mean(z["seconds"] for z in ls)))
    write("capacity-summary.csv",caps)
