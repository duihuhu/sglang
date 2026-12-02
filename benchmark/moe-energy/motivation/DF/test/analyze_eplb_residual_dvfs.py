#!/usr/bin/env python3
"""Estimate residual per-rank DVFS saving from public EPLB summary moments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from optimize_v2 import Surface, evaluate, optimize_uniform

ROOT = Path(__file__).resolve().parent
EPS = (8, 16, 32)
GLOBAL_MS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
TARGET_MAXMEAN = 1.109
TARGET_CV = 0.0508
MAXMEAN_TOLERANCE = 0.005
SAMPLES_PER_EP = 1000
SEED = 20261020
BASELINE_FREQ_MHZ = 1410


def sample_shapes(ep: int, rng: np.random.Generator) -> list[np.ndarray]:
    shapes: list[np.ndarray] = []
    while len(shapes) < SAMPLES_PER_EP:
        z = rng.normal(size=ep)
        z -= z.mean()
        z *= TARGET_CV / (z.std() + 1e-12)
        shape = 1.0 + z
        if (
            TARGET_MAXMEAN - MAXMEAN_TOLERANCE
            <= shape.max()
            <= TARGET_MAXMEAN + MAXMEAN_TOLERANCE
            and shape.min() > 0
        ):
            shapes.append(shape)
    return shapes


def map_assignments(shape: np.ndarray, global_m: int) -> list[int]:
    total = 8 * global_m
    raw = shape * (total / len(shape))
    mapped = np.floor(raw).astype(int)
    remainder = total - int(mapped.sum())
    order = np.argsort(-(raw - mapped), kind="stable")
    mapped[order[:remainder]] += 1
    return mapped.tolist()


def evaluate_shape(
    surface: Surface, ep: int, global_m: int, shape: np.ndarray
) -> dict:
    assignments = map_assignments(shape, global_m)
    frequencies = surface.scenario_frequencies(ep, global_m)
    options = [
        [surface.predict(ep, global_m, count, freq, "mean") for freq in frequencies]
        for count in assignments
    ]
    baseline_points = [
        next(point for point in rank if point.freq_mhz == BASELINE_FREQ_MHZ)
        for rank in options
    ]
    baseline = evaluate(baseline_points)
    slo_ms = baseline["barrier_tmax_ms"]
    critical = int(np.argmax([point.latency_ms for point in baseline_points]))
    chosen = []
    for rank_index, rank in enumerate(options):
        if rank_index == critical:
            point = next(
                candidate
                for candidate in rank
                if candidate.freq_mhz == BASELINE_FREQ_MHZ
            )
        else:
            point = min(
                (candidate for candidate in rank if candidate.latency_ms <= slo_ms + 1e-12),
                key=lambda candidate: (
                    candidate.execution_energy_mj
                    + candidate.idle_power_w * (slo_ms - candidate.latency_ms),
                    candidate.freq_mhz,
                ),
            )
        chosen.append(point)
    perrank = evaluate(chosen, slo_ms)
    uniform, _ = optimize_uniform(options, slo_ms)
    return {
        "rank_assignments": assignments,
        "actual_maxmean": max(assignments) / (sum(assignments) / ep),
        "actual_cv": float(np.std(assignments) / np.mean(assignments)),
        "critical_rank": critical,
        "baseline_energy_mj": baseline["total_energy_mj"],
        "perrank_energy_mj": perrank["total_energy_mj"],
        "perrank_frequencies_mhz": perrank["frequencies_mhz"],
        "best_uniform_energy_mj": uniform["total_energy_mj"],
        "best_uniform_freq_mhz": uniform["frequencies_mhz"][0],
        "saving_pct": 100.0
        * (1.0 - perrank["total_energy_mj"] / baseline["total_energy_mj"]),
        "saving_vs_best_uniform_pct": 100.0
        * (1.0 - perrank["total_energy_mj"] / uniform["total_energy_mj"]),
    }


def summarize(samples: list[dict]) -> dict:
    values = np.asarray([sample["saving_pct"] for sample in samples])
    uniform_values = np.asarray(
        [sample["saving_vs_best_uniform_pct"] for sample in samples]
    )
    actual_maxmeans = np.asarray([sample["actual_maxmean"] for sample in samples])
    actual_cvs = np.asarray([sample["actual_cv"] for sample in samples])
    order = np.argsort(values)
    return {
        "instances": len(samples),
        "mean_saving_pct": float(values.mean()),
        "median_saving_pct": float(np.median(values)),
        "min_saving_pct": float(values.min()),
        "p10_saving_pct": float(np.quantile(values, 0.1)),
        "p90_saving_pct": float(np.quantile(values, 0.9)),
        "max_saving_pct": float(values.max()),
        "mean_saving_vs_best_uniform_pct": float(uniform_values.mean()),
        "median_saving_vs_best_uniform_pct": float(np.median(uniform_values)),
        "mean_actual_maxmean": float(actual_maxmeans.mean()),
        "mean_actual_cv": float(actual_cvs.mean()),
        "min_example": samples[int(order[0])],
        "median_example": samples[int(order[len(order) // 2])],
        "max_example": samples[int(order[-1])],
    }


def main() -> int:
    surface = Surface.from_paths(sorted((ROOT / "data").glob("*.jsonl")))
    rng = np.random.default_rng(SEED)
    results = {}
    for ep in EPS:
        shapes = sample_shapes(ep, rng)
        results[str(ep)] = {}
        for global_m in GLOBAL_MS:
            samples = [
                evaluate_shape(surface, ep, global_m, shape) for shape in shapes
            ]
            results[str(ep)][str(global_m)] = summarize(samples)
    payload = {
        "schema_version": 2,
        "method": (
            "Monte Carlo normalized rank vectors with exact CV=0.0508 and "
            "max/mean within 1.109±0.005; exact total 8*M by largest remainder; "
            "all-1410 baseline; critical rank pinned at 1410; other ranks "
            "independently minimize execution plus barrier-wait energy"
        ),
        "seed": SEED,
        "global_ms": list(GLOBAL_MS),
        "target_maxmean": TARGET_MAXMEAN,
        "target_cv": TARGET_CV,
        "samples_per_ep": SAMPLES_PER_EP,
        "results": results,
    }
    output = ROOT / "figs" / "eplb_residual_dvfs_ep8_ep16_ep32_by_m.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("M," + ",".join(
        f"EP{ep}_all1410,EP{ep}_best_uniform,EP{ep}_actual_mm,EP{ep}_actual_cv"
        for ep in EPS
    ))
    for global_m in GLOBAL_MS:
        fields = []
        for ep in EPS:
            summary = results[str(ep)][str(global_m)]
            fields.extend([
                f"{summary['mean_saving_pct']:.4f}",
                f"{summary['mean_saving_vs_best_uniform_pct']:.4f}",
                f"{summary['mean_actual_maxmean']:.4f}",
                f"{summary['mean_actual_cv']:.4f}",
            ])
        print(f"{global_m}," + ",".join(fields))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
