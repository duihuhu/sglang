#!/usr/bin/env python3
"""Exact discrete-frequency optimizer for collect_v2 virtual-EP shards.

The synchronized expert-core model is::

    E = sum_r(Eexec_r + Pidle(freq_r) * (Tbarrier - T_r))

where ``Tbarrier=max(T_r)``. Frequencies are inferred from successful kernel
rows and are never interpolated. Assignment counts may be linearly interpolated
between samples at the *same* global M and frequency, but extrapolation and M
interpolation are deliberately rejected.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

SCHEMA_VERSION = "virtual-ep-energy-v2"
# Formal expanded collection target. Surfaces remain data-driven so the original
# six-frequency shards continue to work when supplied on their own.
MEASURED_FREQS = (450, 690, 810, 930, 1050, 1170, 1230, 1260, 1290, 1320, 1350, 1380, 1410)
BASELINE_FREQ_MHZ = 1410
DEFAULT_SHARDS = (
    "data/v2_ep2_gpu4.jsonl", "data/v2_ep4_gpu5.jsonl",
    "data/v2_ep8_lowM_gpu6.jsonl", "data/v2_ep8_highM_gpu6.jsonl",
)


class Point(NamedTuple):
    freq_mhz: int
    latency_ms: float
    execution_energy_mj: float
    idle_power_w: float


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL in {path} line {number}: {exc}") from exc
    return rows


class Surface:
    """V2 surface with strict bounds and pooled idle sensitivity statistics."""

    def __init__(self, rows: Iterable[dict]):
        kernel_samples: dict[tuple[int, int, int, int], list[tuple[float, float]]] = {}
        idle_samples: dict[int, list[float]] = {}
        for row in rows:
            if row.get("status") != "ok" or row.get("schema_version") != SCHEMA_VERSION:
                continue
            freq = int(row.get("freq_mhz_locked", -1))
            if freq <= 0:
                continue
            if row.get("record_type") == "idle":
                idle_samples.setdefault(freq, []).append(float(row["average_power_w"]))
            elif row.get("record_type") == "expert_kernel":
                key = (int(row["virtual_ep"]), int(row["global_m"]),
                       int(row["rank_assignments"]), freq)
                latency_us = row.get("latency_cuda_us", row.get("latency_wall_us"))
                kernel_samples.setdefault(key, []).append(
                    (float(latency_us) / 1000.0, float(row["energy_per_call_mj"])))
        self.kernel = {
            key: (sum(x[0] for x in vals) / len(vals),
                  sum(x[1] for x in vals) / len(vals))
            for key, vals in kernel_samples.items()
        }
        self._samples: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
        self._scenario_freqs: dict[tuple[int, int], set[int]] = {}
        for (ep, global_m, assignment, freq), value in self.kernel.items():
            self._samples.setdefault((ep, global_m, freq), {})[assignment] = value
            self._scenario_freqs.setdefault((ep, global_m), set()).add(freq)
        self._bounds = {
            key: (min(samples), max(samples))
            for key, samples in self._samples.items()
        }
        self.idle_samples = idle_samples
        self.idle = {
            mode: {f: fn(values) for f, values in idle_samples.items()}
            for mode, fn in (("mean", lambda x: sum(x) / len(x)),
                             ("min", min), ("max", max))
        }
        if not self.kernel:
            raise ValueError("no successful v2 expert_kernel rows")
        self.frequencies = tuple(sorted({key[3] for key in self.kernel}))

    @classmethod
    def from_paths(cls, paths: Sequence[Path]) -> "Surface":
        if not paths:
            raise ValueError("at least one shard is required")
        return cls(row for path in paths for row in read_jsonl(path))

    def scenario_frequencies(self, ep: int, global_m: int) -> tuple[int, ...]:
        """Frequencies present at every sampled assignment for one exact EP/M."""
        by_assignment: dict[int, set[int]] = {}
        for (e, m, freq), samples in self._samples.items():
            if (e, m) != (ep, global_m):
                continue
            for assignment in samples:
                by_assignment.setdefault(assignment, set()).add(freq)
        if not by_assignment:
            raise ValueError(f"no same-M surface for EP{ep}, global_m={global_m}")
        common = set.intersection(*by_assignment.values())
        return tuple(sorted(common))

    def assignment_bounds(self, ep: int, global_m: int, freq: int) -> tuple[int, int]:
        try:
            return self._bounds[(ep, global_m, freq)]
        except KeyError as exc:
            raise ValueError(
                f"no samples for EP{ep}, global_m={global_m}, freq={freq}"
            ) from exc

    def predict(self, ep: int, global_m: int, assignments: int, freq: int,
                idle_mode: str = "mean") -> Point:
        if freq not in self.frequencies:
            raise ValueError(f"frequency must be one of {list(self.frequencies)}; got {freq}")
        if idle_mode not in self.idle:
            raise ValueError("idle_mode must be mean, min, or max")
        samples = self._samples.get((ep, global_m, freq), {})
        if not samples:
            raise ValueError(
                f"no same-M surface for EP{ep}, global_m={global_m}, freq={freq}")
        if freq not in self.idle[idle_mode]:
            raise ValueError(f"missing idle samples for used frequency {freq}")
        xs = sorted(samples)
        if assignments < xs[0] or assignments > xs[-1]:
            raise ValueError(
                f"assignments={assignments} outside sampled same-M range [{xs[0]}, {xs[-1]}] "
                f"for EP{ep}, M={global_m}, {freq} MHz")
        if assignments in samples:
            latency, energy = samples[assignments]
        else:
            hi_index = next(i for i, value in enumerate(xs) if value > assignments)
            lo, hi = xs[hi_index - 1], xs[hi_index]
            alpha = (assignments - lo) / (hi - lo)
            latency = samples[lo][0] + alpha * (samples[hi][0] - samples[lo][0])
            energy = samples[lo][1] + alpha * (samples[hi][1] - samples[lo][1])
        return Point(freq, latency, energy, self.idle[idle_mode][freq])


def assignments_from_ratios(global_m: int, ratios: Sequence[float]) -> list[int]:
    """Largest-remainder allocation totaling exactly globalAssignments=8*M."""
    if global_m <= 0 or not ratios or any(not math.isfinite(x) or x < 0 for x in ratios):
        raise ValueError("M must be positive and rank ratios finite/nonnegative")
    total_ratio = sum(ratios)
    if total_ratio <= 0:
        raise ValueError("rank ratios must have positive sum")
    total = 8 * global_m
    raw = [total * ratio / total_ratio for ratio in ratios]
    result = [math.floor(value) for value in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - result[i]), i))
    for i in order[:total - sum(result)]:
        result[i] += 1
    assert sum(result) == total
    return result


def evaluate(points: Sequence[Point], barrier_ms: float | None = None) -> dict:
    if not points:
        raise ValueError("at least one rank point is required")
    actual_tmax = max(point.latency_ms for point in points)
    barrier = actual_tmax if barrier_ms is None else barrier_ms
    if barrier + 1e-12 < actual_tmax:
        raise ValueError("barrier cannot precede rank completion")
    execution = sum(point.execution_energy_mj for point in points)
    waiting = sum(point.idle_power_w * (barrier - point.latency_ms) for point in points)
    total = execution + waiting
    return {
        "frequencies_mhz": [point.freq_mhz for point in points],
        "rank_latency_ms": [point.latency_ms for point in points],
        "barrier_tmax_ms": barrier,
        "actual_tmax_ms": actual_tmax,
        "execution_energy_mj": execution,
        "barrier_waiting_energy_mj": waiting,
        "total_energy_mj": total,
        "total_energy_j": total / 1000.0,
    }


def _key(score: dict) -> tuple:
    return score["total_energy_mj"], score["barrier_tmax_ms"], score["frequencies_mhz"]


def optimize_perrank(options: Sequence[Sequence[Point]], slo_ms: float) -> tuple[dict | None, int]:
    """Exact optimization by enumerating candidate barriers, not Cartesian vectors."""
    candidates = sorted({p.latency_ms for rank in options for p in rank if p.latency_ms <= slo_ms})
    best: dict | None = None
    feasible_tmax = 0
    for tmax in candidates:
        chosen: list[Point] = []
        for rank in options:
            feasible = [p for p in rank if p.latency_ms <= tmax + 1e-12]
            if not feasible:
                break
            chosen.append(min(feasible, key=lambda p:
                              (p.execution_energy_mj + p.idle_power_w * (tmax - p.latency_ms),
                               p.freq_mhz)))
        if len(chosen) != len(options):
            continue
        feasible_tmax += 1
        score = evaluate(chosen, tmax)
        if best is None or _key(score) < _key(best):
            best = score
    return best, feasible_tmax


def optimize_uniform(options: Sequence[Sequence[Point]], slo_ms: float) -> tuple[dict | None, int]:
    candidates = []
    rank_maps = [{point.freq_mhz: point for point in rank} for rank in options]
    common_freqs = sorted(set.intersection(*(set(rank) for rank in rank_maps)))
    for freq in common_freqs:
        points = [rank[freq] for rank in rank_maps]
        score = evaluate(points)
        if score["barrier_tmax_ms"] <= slo_ms + 1e-12:
            candidates.append(score)
    return (min(candidates, key=_key) if candidates else None), len(candidates)


def optimize_scenario(surface: Surface, ep: int, global_m: int,
                      rank_ratios: Sequence[float], slo_factor: float = 1.0,
                      idle_mode: str = "mean",
                      frequencies_mhz: Sequence[int] | None = None) -> dict:
    if ep != len(rank_ratios):
        raise ValueError(f"EP{ep} requires exactly {ep} explicit rank ratios")
    if slo_factor <= 0:
        raise ValueError("SLO factor must be positive")
    assignments = assignments_from_ratios(global_m, rank_ratios)
    if frequencies_mhz is None:
        candidates = sorted(surface._scenario_freqs.get((ep, global_m), ()))
        frequencies = tuple(
            freq for freq in candidates
            if freq in surface.idle[idle_mode]
            and all(surface.assignment_bounds(ep, global_m, freq)[0] <= count <=
                    surface.assignment_bounds(ep, global_m, freq)[1]
                    for count in assignments))
    else:
        frequencies = tuple(frequencies_mhz)
    if not frequencies or len(set(frequencies)) != len(frequencies):
        raise ValueError("frequencies_mhz must be nonempty and unique")
    # Predictability is frequency-local: sparse incremental shards need not have
    # the same clocks at every sampled assignment coordinate.
    for freq in frequencies:
        for count in assignments:
            surface.predict(ep, global_m, count, freq, idle_mode)
    if BASELINE_FREQ_MHZ not in frequencies:
        raise ValueError(
            f"EP{ep}, global_m={global_m} frequency intersection must include "
            f"{BASELINE_FREQ_MHZ} MHz; got {list(frequencies)}")
    missing_idle = set(frequencies) - set(surface.idle[idle_mode])
    if missing_idle:
        raise ValueError(f"missing idle samples for used frequencies {sorted(missing_idle)}")
    options = [[surface.predict(ep, global_m, count, freq, idle_mode)
                for freq in frequencies] for count in assignments]
    option_maps = [{point.freq_mhz: point for point in rank} for rank in options]
    all1410 = evaluate([rank[BASELINE_FREQ_MHZ] for rank in option_maps])
    slo_ms = all1410["barrier_tmax_ms"] * slo_factor
    uniform, uniform_count = optimize_uniform(options, slo_ms)
    perrank, tmax_count = optimize_perrank(options, slo_ms)
    return {
        "ep": ep, "global_m": global_m, "global_assignments": 8 * global_m,
        "rank_ratios": list(rank_ratios), "rank_assignments": assignments,
        "available_frequencies_mhz": list(frequencies), "idle_mode": idle_mode,
        "expert_core_slo": {"definition": "all1410_tmax_ms * factor",
                            "factor": slo_factor, "slo_ms": slo_ms},
        "all1410": all1410, "uniform": uniform, "perrank": perrank,
        "uniform_feasible_count": uniform_count,
        "perrank_candidate_tmax_count": tmax_count,
        "search": "exact candidate-Tmax dynamic optimization; no Pareto pruning or Cartesian product",
    }


def write_outputs(results: list[dict], json_path: Path, tsv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "virtual-ep-energy-optimization-v2",
        "frequencies_mhz": sorted({freq for result in results
                                   for freq in result["available_frequencies_mhz"]}),
        "formal_target_frequencies_mhz": list(MEASURED_FREQS),
        "energy_model": "execution_energy + idle_power * barrier_waiting_time",
        "idle_sensitivity": "mean/min/max across all supplied shards at each frequency",
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = ["ep", "global_m", "global_assignments", "rank_ratios", "rank_assignments",
              "idle_mode", "slo_factor", "slo_ms", "policy", "frequencies_mhz",
              "barrier_tmax_ms", "execution_energy_mj", "barrier_waiting_energy_mj",
              "total_energy_mj", "saving_vs_all1410_pct"]
    with tsv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for result in results:
            baseline = result["all1410"]["total_energy_mj"]
            for policy in ("all1410", "uniform", "perrank"):
                score = result[policy]
                if score is None:
                    continue
                writer.writerow({
                    "ep": result["ep"], "global_m": result["global_m"],
                    "global_assignments": result["global_assignments"],
                    "rank_ratios": ",".join(map(str, result["rank_ratios"])),
                    "rank_assignments": ",".join(map(str, result["rank_assignments"])),
                    "idle_mode": result["idle_mode"],
                    "slo_factor": result["expert_core_slo"]["factor"],
                    "slo_ms": result["expert_core_slo"]["slo_ms"], "policy": policy,
                    "frequencies_mhz": ",".join(map(str, score["frequencies_mhz"])),
                    **{k: score[k] for k in fields if k in score},
                    "saving_vs_all1410_pct": 100.0 * (1.0 - score["total_energy_mj"] / baseline),
                })


def parse_scenario(text: str) -> tuple[int, int, list[float]]:
    try:
        ep_text, m_text, ratios_text = text.split(":", 2)
        ratios = [float(x) for x in ratios_text.split(",")]
        ep, global_m = int(ep_text), int(m_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("scenario must be EP:M:r0,r1,...") from exc
    if len(ratios) != ep:
        raise argparse.ArgumentTypeError(f"EP{ep} scenario needs {ep} ratios")
    return ep, global_m, ratios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", dest="shards",
                        help="collect_v2 JSONL; repeat (defaults to all four v2 shards)")
    parser.add_argument("--scenario", type=parse_scenario, action="append", required=True,
                        help="explicit EP:M:rank-ratios, e.g. 8:8192:4,2,1,1,1,1,1,1")
    parser.add_argument("--slo-factor", type=float, nargs="+", default=[1.0])
    parser.add_argument("--json", type=Path, default=Path("optimization_v2.json"))
    parser.add_argument("--tsv", type=Path, default=Path("optimization_v2.tsv"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    here = Path(__file__).resolve().parent
    shards = args.shards or [here / path for path in DEFAULT_SHARDS]
    surface = Surface.from_paths(shards)
    results = [optimize_scenario(surface, ep, m, ratios, factor, idle_mode)
               for ep, m, ratios in args.scenario
               for factor in args.slo_factor
               for idle_mode in ("mean", "min", "max")]
    write_outputs(results, args.json, args.tsv)
    print(f"wrote {len(results)} scenario/sensitivity rows to {args.json} and {args.tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
