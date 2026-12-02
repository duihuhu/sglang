"""Generate a one-panel bandwidth figure from a complete matched-read sweep."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("job", type=int)
args = parser.parse_args()
root = Path(__file__).resolve().parent
source = root / "results" / f"matched-reads-{args.job}.jsonl"
rows = [json.loads(line) for line in source.read_text().splitlines()]
depths = [4, 8, 16, 32]
series = [
    ("host_gpu", "Host to GPU", "#25815c", "^"),
    ("ssd_host_gpu", "NVMe to host to GPU", "#b54330", "s"),
]
shown_routes = {route for route, *_ in series}
rows = [row for row in rows if row["route"] in shown_routes]
assert len(rows) == len(depths) * len(series)
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})
fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
for route, label, color, marker in series:
    by_depth = {row["depth"]: row for row in rows if row["route"] == route}
    assert set(by_depth) == set(depths)
    for row in by_depth.values():
        assert row["chunk_MiB"] == 32 and row["extent_bytes"] == 8 * 2**30
        assert len(row["repeats"]) == 3
        assert row["physical_read_bytes"] == [0 if route == "host_gpu" else 8 * 2**30] * 4
    rates = [by_depth[q]["GBps"] for q in depths]
    legend_label = f"{label}: {min(rates):.2f}–{max(rates):.2f} GB/s"
    ax.plot(depths, rates, marker=marker, label=legend_label, color=color)
ax.set(xlabel="Concurrent 32 MiB transfers (depth)", ylabel="Application bandwidth (GB/s)",
       xticks=depths, ylim=(0, None), title="KV restore bandwidth under matched settings")
ax.legend(frameon=False, loc="center right")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
for fmt in ("pdf", "png"):
    fig.savefig(root / f"tiered-kv-bandwidth-matched.{fmt}", dpi=180)
