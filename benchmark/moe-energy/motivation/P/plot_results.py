"""Plot measured storage read bandwidth with a separately measured H2D reference."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent/"results"
def rows(name):return [json.loads(x) for x in (R/name).read_text().splitlines()]
fig,left=plt.subplots(figsize=(6.2,4.0),layout="constrained")
ds=rows("deep-reads-1253.jsonl")
for route,label,color in [("ssd_only","NVMe to host","#175e9c"),("ssd_host_gpu","NVMe to host to GPU","#b54330")]:
    data=[d for d in ds if d["route"]==route and d["chunk_MiB"]==32]
    left.plot([d["depth"] for d in data],[d["GBps"] for d in data],"o-",label=label,color=color)
peak=max((d for d in rows("transport-1249.jsonl") if d["route"]=="host_gpu" and d["direction"]=="read"), key=lambda d:d["GBps"])
left.axhline(peak["GBps"], color="#25815c", linestyle="--", label=f"Host to GPU peak: {peak['GBps']:.2f} GB/s\n(separate test: {peak['chunk_MiB']} MiB, depth {peak['depth']})")
left.set(xlabel="Concurrent 32 MiB NVMe reads",ylabel="Application bandwidth (GB/s)",xticks=[4,8,16,32],ylim=(0,28),title="KV restore bandwidth: NVMe paths and host reference")
left.legend(frameon=False,loc="center right")
left.spines[["top","right"]].set_visible(False)
left.grid(axis="y",alpha=.2)
left.set_axisbelow(True)
for ext in ["png","pdf"]:fig.savefig(R/f"tiered-kv-summary.{ext}",dpi=170)
