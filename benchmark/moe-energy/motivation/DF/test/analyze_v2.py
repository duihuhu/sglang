#!/usr/bin/env python3
"""Render optimize_v2 JSON as an energy summary figure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(input_path: Path, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(input_path.read_text(encoding="utf-8"))["results"]
    mean_rows = [row for row in rows if row["idle_mode"] == "mean"]
    if not mean_rows:
        raise ValueError("no mean-idle results to plot")
    labels = [f'EP{r["ep"]} M={r["global_m"]}\nratios={r["rank_ratios"]}\nSLO×{r["expert_core_slo"]["factor"]}'
              for r in mean_rows]
    x = list(range(len(mean_rows)))
    width = 0.25
    fig, (ax, sens) = plt.subplots(2, 1, figsize=(max(9, len(x) * 1.3), 8),
                                   gridspec_kw={"height_ratios": [2, 1]})
    for offset, policy, label in ((-width, "all1410", "all 1410"),
                                  (0, "uniform", "best uniform"),
                                  (width, "perrank", "best per-rank")):
        values = [r[policy]["total_energy_mj"] if r[policy] else float("nan") for r in mean_rows]
        ax.bar([v + offset for v in x], values, width, label=label)
    ax.set_ylabel("Expert-core energy (mJ)")
    ax.set_title("Virtual-EP exact discrete-frequency optimization")
    ax.grid(axis="y", alpha=.25); ax.legend()

    keyed = {(r["ep"], r["global_m"], tuple(r["rank_ratios"]),
              r["expert_core_slo"]["factor"], r["idle_mode"]): r for r in rows}
    low, high, center = [], [], []
    for row in mean_rows:
        base = (row["ep"], row["global_m"], tuple(row["rank_ratios"]),
                row["expert_core_slo"]["factor"])
        vals = [keyed[base + (mode,)]["perrank"]["total_energy_mj"]
                if keyed[base + (mode,)]["perrank"] else float("nan")
                for mode in ("min", "mean", "max")]
        low.append(vals[1] - vals[0]); center.append(vals[1]); high.append(vals[2] - vals[1])
    sens.errorbar(x, center, yerr=[low, high], fmt="o", capsize=5,
                  label="per-rank optimum; idle min/mean/max")
    sens.set_ylabel("Energy (mJ)"); sens.grid(axis="y", alpha=.25); sens.legend()
    sens.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("optimization_v2.png"))
    args = parser.parse_args(); render(args.input, args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
