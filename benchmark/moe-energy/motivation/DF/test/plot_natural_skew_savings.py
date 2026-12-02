#!/usr/bin/env python3
"""Plot DVFS savings for every actual Fig. 2 skew-hot layer shape."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from build_high_ep_plans import (  # noqa: E402
    DEFAULT_PARTITIONS,
    DEFAULT_RAW,
    EXPERTS,
    load_routes,
)
import numpy as np  # noqa: E402

from optimize_v2 import (  # noqa: E402
    BASELINE_FREQ_MHZ,
    Surface,
    optimize_scenario,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SUMMARY = (
    ROOT.parents[2] / "exp/req-imbalanced/data/measurements/ep-partitions-16k/summary.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "figs"
EPS = (2, 4, 8, 16, 32, 64, 128)
IDEAL_GLOBAL_MS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
WORKLOAD = "ShareGPT natural Decode-state routes"
COMPOSITION = "skew_hot"
FIELDS = (
    "workload",
    "composition",
    "source_states",
    "source_assignments",
    "ep",
    "layer",
    "actual_maxmean",
    "global_m",
    "source_rank_assignments",
    "mapped_rank_assignments",
    "status",
    "reason",
    "uniform_energy_mj",
    "perrank_energy_mj",
    "saving_pct",
    "uniform_freqs_mhz",
    "perrank_freqs_mhz",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--partitions", type=Path, default=DEFAULT_PARTITIONS)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    return parser.parse_args()


def largest_remainder(values: np.ndarray, total: int) -> tuple[int, ...]:
    """Preserve proportions deterministically while forcing an exact total."""
    if (
        total <= 0
        or values.ndim != 1
        or np.any(values < 0)
        or int(values.sum()) <= 0
    ):
        raise ValueError(
            "largest-remainder inputs must be one positive vector and total"
        )
    scaled = values.astype(float) * total / float(values.sum())
    floors = np.floor(scaled).astype(int)
    remainder = total - int(floors.sum())
    order = sorted(
        range(len(values)),
        key=lambda index: (-(scaled[index] - floors[index]), index),
    )
    floors[order[:remainder]] += 1
    result = tuple(int(value) for value in floors)
    if sum(result) != total:
        raise AssertionError(
            "largest-remainder allocation has the wrong total"
        )
    return result


def load_shapes(
    path: Path, partitions: Path, raw: Path
) -> tuple[dict[int, list[dict]], int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    composition = payload["compositions"][COMPOSITION]
    source_states = int(composition["rows"])
    source_assignments = int(composition["assignments_per_layer"])
    ep8_loads = np.asarray(composition["layer_rank_loads"], dtype=int)
    if ep8_loads.shape != (48, 8):
        raise ValueError(
            f"Expected skew_hot layer_rank_loads shape (48, 8), got {ep8_loads.shape}"
        )
    if source_states != 16384 or source_assignments != 131072:
        raise ValueError(
            f"Unexpected source scale: {source_states} states, {source_assignments} assignments"
        )
    if not np.all(ep8_loads.sum(axis=1) == source_assignments):
        raise ValueError("Every source layer must match assignments_per_layer")

    routes, _ = load_routes(partitions, raw)
    expert_counts = np.stack(
        [
            np.bincount(layer.ravel(), minlength=EXPERTS)
            for layer in routes.transpose(1, 0, 2)
        ]
    )
    shapes: dict[int, list[dict]] = {}
    for ep in EPS:
        if ep <= 8:
            grouped = ep8_loads.reshape(48, ep, 8 // ep).sum(axis=2)
        else:
            grouped = expert_counts.reshape(48, ep, EXPERTS // ep).sum(axis=2)
        shapes[ep] = [
            {
                "layer": layer,
                "source_loads": tuple(int(value) for value in loads),
                "actual_maxmean": float(loads.max() / loads.mean()),
            }
            for layer, loads in enumerate(grouped)
        ]
    return shapes, source_states, source_assignments


def common_global_ms(surface: Surface) -> tuple[int, ...]:
    available = {
        ep: {m for e, m, _, _ in surface.kernel if e == ep} for ep in EPS
    }
    common = set.intersection(*(available[ep] for ep in EPS))
    return tuple(m for m in IDEAL_GLOBAL_MS if m in common)


def unavailable_reason(exc: ValueError) -> str:
    message = str(exc)
    if "no same-M surface" in message:
        return "no exact-M measured surface"
    if (
        "outside sampled same-M range" in message
        or "nonempty and unique" in message
    ):
        return "mapped rank load outside measured same-M assignment bounds"
    if "frequency intersection must include" in message:
        return f"no common in-bounds {BASELINE_FREQ_MHZ} MHz baseline"
    return f"policy unavailable: {message}"


def evaluate_cells(
    surface: Surface,
    shapes: dict[int, list[dict]],
    source_states: int,
    source_assignments: int,
    global_ms: tuple[int, ...],
) -> list[dict]:
    rows: list[dict] = []
    for ep in EPS:
        for shape in shapes[ep]:
            for global_m in global_ms:
                mapped = largest_remainder(
                    np.asarray(shape["source_loads"]), 8 * global_m
                )
                row = {
                    "workload": WORKLOAD,
                    "composition": COMPOSITION,
                    "source_states": source_states,
                    "source_assignments": source_assignments,
                    "ep": ep,
                    "layer": shape["layer"],
                    "actual_maxmean": shape["actual_maxmean"],
                    "global_m": global_m,
                    "source_rank_assignments": ",".join(
                        map(str, shape["source_loads"])
                    ),
                    "mapped_rank_assignments": ",".join(map(str, mapped)),
                    "status": "unavailable",
                    "reason": "",
                    "uniform_energy_mj": "",
                    "perrank_energy_mj": "",
                    "saving_pct": "",
                    "uniform_freqs_mhz": "",
                    "perrank_freqs_mhz": "",
                }
                try:
                    result = optimize_scenario(
                        surface, ep, global_m, mapped, 1.0, "mean"
                    )
                except ValueError as exc:
                    row["reason"] = unavailable_reason(exc)
                else:
                    uniform, perrank = result["uniform"], result["perrank"]
                    if uniform is None or perrank is None:
                        row["reason"] = (
                            "uniform or per-rank policy infeasible under all-1410 SLO"
                        )
                    else:
                        if result["rank_assignments"] != list(mapped):
                            raise AssertionError(
                                "optimizer changed exact mapped assignments"
                            )
                        uniform_energy = float(uniform["total_energy_mj"])
                        perrank_energy = float(perrank["total_energy_mj"])
                        row.update(
                            {
                                "status": "ok",
                                "reason": "",
                                "uniform_energy_mj": uniform_energy,
                                "perrank_energy_mj": perrank_energy,
                                "saving_pct": 100.0
                                * (1.0 - perrank_energy / uniform_energy),
                                "uniform_freqs_mhz": ",".join(
                                    map(str, uniform["frequencies_mhz"])
                                ),
                                "perrank_freqs_mhz": ",".join(
                                    map(str, perrank["frequencies_mhz"])
                                ),
                            }
                        )
                rows.append(row)
    expected = len(EPS) * 48 * len(global_ms)
    if len(rows) != expected:
        raise AssertionError(f"Expected {expected} cells, got {len(rows)}")
    return rows


def write_tsv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    float_fields = {
        "actual_maxmean",
        "uniform_energy_mj",
        "perrank_energy_mj",
        "saving_pct",
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        f"{row[field]:.9f}"
                        if field in float_fields and row[field] != ""
                        else row[field]
                    )
                    for field in FIELDS
                }
            )


REPRESENTATIVE_GLOBAL_MS = (32, 128, 512, 2048, 8192, 32768)
REPRESENTATIVE_LAYER_QUANTILES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def representative_layers(ep_rows: list[dict]) -> list[tuple[int, float]]:
    ordered = sorted(
        {int(row["layer"]): float(row["actual_maxmean"]) for row in ep_rows}.items(),
        key=lambda item: (item[1], item[0]),
    )
    indices = [round(quantile * (len(ordered) - 1)) for quantile in REPRESENTATIVE_LAYER_QUANTILES]
    if len(set(indices)) != len(indices):
        raise AssertionError("representative skew quantiles must map to unique layers")
    return [ordered[index] for index in indices]


def plot_ep(
    rows: list[dict], ep: int, path: Path, norm: Normalize
) -> None:
    ep_rows = [row for row in rows if row["ep"] == ep]
    selected_layers = representative_layers(ep_rows)
    row_by_key = {(int(row["layer"]), int(row["global_m"])): row for row in ep_rows}
    values = np.full((len(selected_layers), len(REPRESENTATIVE_GLOBAL_MS)), np.nan)
    for y, (layer, _) in enumerate(selected_layers):
        for x, global_m in enumerate(REPRESENTATIVE_GLOBAL_MS):
            row = row_by_key[(layer, global_m)]
            if row["status"] == "ok":
                values[y, x] = float(row["saving_pct"])

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#C8C8C8")
    fig, axis = plt.subplots(figsize=(9.2, 6.8))
    image = axis.imshow(values, aspect="auto", interpolation="none", cmap=cmap, norm=norm)
    axis.set_title(
        f"EP{ep}: per-rank DVFS energy saving across routing skew",
        fontsize=15, fontweight="bold", pad=12,
    )
    axis.set_xticks(
        range(len(REPRESENTATIVE_GLOBAL_MS)),
        [f"{value:,}" for value in REPRESENTATIVE_GLOBAL_MS],
    )
    axis.set_yticks(
        range(len(selected_layers)),
        [
            f"P{round(100 * quantile):02d} · L{layer:02d} · {skew:.3f}"
            for quantile, (layer, skew) in zip(REPRESENTATIVE_LAYER_QUANTILES, selected_layers)
        ],
    )
    axis.set_xlabel("Global M (tokens)", fontsize=11)
    axis.set_ylabel("Skew quantile · actual layer · max/mean", fontsize=11)
    axis.set_xticks(np.arange(-0.5, len(REPRESENTATIVE_GLOBAL_MS), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(selected_layers), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.2, alpha=0.9)
    axis.tick_params(which="minor", bottom=False, left=False)
    for y in range(len(selected_layers)):
        for x in range(len(REPRESENTATIVE_GLOBAL_MS)):
            if np.isfinite(values[y, x]):
                rgba = cmap(norm(values[y, x]))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                axis.text(
                    x, y, f"{values[y, x]:.1f}", ha="center", va="center",
                    fontsize=9.5, fontweight="semibold",
                    color="black" if luminance > 0.53 else "white",
                )
            else:
                axis.text(x, y, "×", ha="center", va="center", fontsize=10, color="#666666")
    colorbar = fig.colorbar(image, ax=axis, orientation="vertical", fraction=0.045, pad=0.035)
    colorbar.set_label("Energy saving vs. best uniform DVFS (%)", fontsize=10)
    fig.text(
        0.5, 0.018,
        "Six actual skew quantiles (P0–P100) · SLO×1.0 · shared color scale across EPs",
        ha="center", va="bottom", fontsize=8.5,
    )
    fig.subplots_adjust(top=0.9, bottom=0.13, left=0.22, right=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


COMBINED_EPS = (4, 8, 16, 32, 64, 128)
COMBINED_GLOBAL_MS = (32, 256, 2048, 16384)
COMBINED_LAYER_QUANTILES = (0.0, 0.33, 0.66, 1.0)
# EP32 EPLB residual-skew estimate from 1,000 Monte Carlo shapes matching
# public EPLB moments (max/mean~=1.109, CV~=0.0508). Savings compare per-rank
# DVFS against the performance-preserving EPLB baseline fixed at 1410 MHz.
EP32_EPLB_SKEW = 1.109
EP32_EPLB_SAVINGS_VS_1410 = {
    32: 24.9547, 256: 23.8223, 2048: 26.2604, 16384: 12.0500,
}


def combined_layers(ep_rows: list[dict]) -> list[tuple[int, float]]:
    ordered = sorted(
        {int(row["layer"]): float(row["actual_maxmean"]) for row in ep_rows}.items(),
        key=lambda item: (item[1], item[0]),
    )
    indices = [round(quantile * (len(ordered) - 1)) for quantile in COMBINED_LAYER_QUANTILES]
    return [ordered[index] for index in indices]


def selected_savings(rows: list[dict], eps: tuple[int, ...]) -> list[float]:
    values: list[float] = []
    for ep in eps:
        ep_rows = [row for row in rows if row["ep"] == ep]
        layers = {layer for layer, _ in combined_layers(ep_rows)}
        values.extend(
            float(row["saving_pct"])
            for row in ep_rows
            if row["status"] == "ok"
            and int(row["layer"]) in layers
            and int(row["global_m"]) in COMBINED_GLOBAL_MS
        )
    return values


def plot_combined(rows: list[dict], path: Path) -> None:
    norm = Normalize(vmin=0.0, vmax=max(selected_savings(rows, COMBINED_EPS)))
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#C8C8C8")
    fig, axes_grid = plt.subplots(2, 3, figsize=(15.2, 9.2), sharex=True)
    image = None
    for panel_index, (axis, ep) in enumerate(zip(axes_grid.ravel(), COMBINED_EPS)):
        ep_rows = [row for row in rows if row["ep"] == ep]
        selected_layers = combined_layers(ep_rows)
        row_by_key = {
            (int(row["layer"]), int(row["global_m"])): row for row in ep_rows
        }
        values = np.full((len(selected_layers), len(COMBINED_GLOBAL_MS)), np.nan)
        for y, (layer, _) in enumerate(selected_layers):
            for x, global_m in enumerate(COMBINED_GLOBAL_MS):
                row = row_by_key[(layer, global_m)]
                if row["status"] == "ok":
                    values[y, x] = float(row["saving_pct"])
        if ep == 32:
            selected_layers[0] = (-1, EP32_EPLB_SKEW)
            values[0, :] = [EP32_EPLB_SAVINGS_VS_1410[m] for m in COMBINED_GLOBAL_MS]
        image = axis.imshow(
            values, aspect="auto", interpolation="none", cmap=cmap, norm=norm
        )
        axis.set_xticks(
            range(len(COMBINED_GLOBAL_MS)),
            [f"{value:,}" for value in COMBINED_GLOBAL_MS],
            fontsize=17,
        )
        axis.set_yticks(
            range(len(selected_layers)),
            [f"{skew:.1f}" for _, skew in selected_layers],
            fontsize=17,
        )
        axis.set_xlabel(
            (
                f"({chr(ord('a') + panel_index)}) EP{ep} · EPLB@1410 baseline"
                if ep == 32 else f"({chr(ord('a') + panel_index)}) EP{ep}"
            ),
            fontsize=22, fontweight="bold", labelpad=11,
        )
        axis.set_ylabel("")
        axis.set_xticks(np.arange(-0.5, len(COMBINED_GLOBAL_MS), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(selected_layers), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.3, alpha=0.92)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.tick_params(axis="both", which="major", labelsize=17)
        if ep == 32:
            axis.add_patch(
                plt.Rectangle(
                    (-0.49, -0.49), len(COMBINED_GLOBAL_MS) - 0.02, 0.98,
                    fill=False, edgecolor="#5B2C83", linewidth=3.0,
                    linestyle="--", clip_on=False,
                )
            )
            axis.get_yticklabels()[0].set_color("#5B2C83")
            axis.get_yticklabels()[0].set_fontweight("bold")
        for y in range(len(selected_layers)):
            for x in range(len(COMBINED_GLOBAL_MS)):
                if np.isfinite(values[y, x]):
                    rgba = cmap(norm(values[y, x]))
                    luminance = (
                        0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    )
                    axis.text(
                        x, y, f"{values[y, x]:.1f}", ha="center", va="center",
                        fontsize=21, fontweight="bold",
                        color="black" if luminance > 0.53 else "white",
                    )
                else:
                    axis.text(
                        x, y, "×", ha="center", va="center", fontsize=21,
                        color="#666666",
                    )
    assert image is not None
    fig.subplots_adjust(
        top=0.985, bottom=0.145, left=0.085, right=0.875, hspace=0.31, wspace=0.26
    )
    colorbar_axis = fig.add_axes((0.91, 0.19, 0.022, 0.70))
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="vertical")
    colorbar.ax.tick_params(labelsize=17)
    colorbar.set_label(
        "Energy saving (%)", fontsize=18, labelpad=12
    )
    row_centers = [
        0.5 * (axes_grid[row, 0].get_position().y0 + axes_grid[row, 0].get_position().y1)
        for row in range(2)
    ]
    for center_y in row_centers:
        fig.text(
            0.018, center_y, "Routing skew (max/mean)", rotation=90,
            ha="center", va="center", fontsize=18, fontweight="semibold",
        )
    fig.text(
        0.485, 0.022, "Per-rank DVFS energy saving across routing skew",
        ha="center", va="bottom", fontsize=24, fontweight="bold",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_all_eps(rows: list[dict], output_dir: Path) -> None:
    selected_values: list[float] = []
    for ep in EPS:
        ep_rows = [row for row in rows if row["ep"] == ep]
        layers = {layer for layer, _ in representative_layers(ep_rows)}
        selected_values.extend(
            float(row["saving_pct"])
            for row in ep_rows
            if row["status"] == "ok"
            and int(row["layer"]) in layers
            and int(row["global_m"]) in REPRESENTATIVE_GLOBAL_MS
        )
    norm = Normalize(vmin=0.0, vmax=max(selected_values))
    for ep in EPS:
        plot_ep(rows, ep, output_dir / f"natural_skew_savings_ep{ep}.pdf", norm)
    plot_combined(rows, output_dir / "natural_skew_savings_ep4_to_ep128.pdf")


def print_summary(rows: list[dict], global_ms: tuple[int, ...]) -> None:
    print(f"global M columns: {','.join(map(str, global_ms))}")
    print(
        f"cells: {len(rows)} total, {sum(row['status'] == 'ok' for row in rows)} ok, "
        f"{sum(row['status'] != 'ok' for row in rows)} unavailable"
    )
    for ep in EPS:
        valid = [
            row for row in rows if row["ep"] == ep and row["status"] == "ok"
        ]
        best = max(valid, key=lambda row: float(row["saving_pct"]))
        values = [float(row["saving_pct"]) for row in valid]
        print(
            f"EP{ep}: coverage={len(valid)}/{48 * len(global_ms)}, range={min(values):.2f}%..{max(values):.2f}%; "
            f"max layer={best['layer']}, M={best['global_m']}, max/mean={best['actual_maxmean']:.3f}"
        )


def main() -> int:
    args = parse_args()
    shards = sorted((ROOT / "data").glob("*.jsonl"))
    if not shards:
        raise ValueError("No JSONL surface shards found in data/")
    surface = Surface.from_paths(shards)
    global_ms = common_global_ms(surface)
    if global_ms != IDEAL_GLOBAL_MS:
        raise ValueError(
            f"Expected exact common M columns {IDEAL_GLOBAL_MS}, got {global_ms}"
        )
    shapes, source_states, source_assignments = load_shapes(
        args.summary, args.partitions, args.raw
    )
    rows = evaluate_cells(
        surface, shapes, source_states, source_assignments, global_ms
    )
    write_tsv(rows, args.output_dir / "natural_skew_savings.tsv")
    plot_all_eps(rows, args.output_dir)
    print_summary(rows, global_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
