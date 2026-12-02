#!/usr/bin/env python3
"""Build high-EP single-rank surface plans from real Fig. 2 expert routes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2] / "exp"
DEFAULT_PARTITIONS = EXPERIMENTS / "req-imbalanced" / "data" / "measurements" / "ep-partitions-16k"
DEFAULT_RAW = EXPERIMENTS / "runtime-rank-dynamics" / "data" / "measurements" / "sharegpt-natural-topk" / "raw"
DEFAULT_OUTPUT = HERE / "plans"
EPS = (16, 32, 64, 128)
MS = tuple(2 ** power for power in range(5, 16))
FREQS = (450, 690, 810, 930, 1050, 1170, 1230, 1260, 1290, 1320, 1350, 1380, 1410)
LAYERS = 48
TOP_K = 8
EXPERTS = 128
SOURCE_M = 16384


def load_routes(partitions: Path, raw: Path) -> tuple[np.ndarray, str]:
    artifact = partitions / "skew_hot_routes.npy"
    if artifact.exists():
        routes = np.load(artifact)
        source = str(artifact.resolve())
    else:
        indices_path = partitions / "indices.npz"
        if indices_path.exists():
            with np.load(indices_path) as indices:
                selected = indices["skew_hot"].astype(np.int64, copy=False)
            all_refs = []
            for meta_path in sorted(raw.glob("*_chunk_*.json")):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for request in meta["requests"]:
                    for offset in range(request["decode_end"] - request["decode_start"]):
                        all_refs.append((meta_path, request, offset))
            refs = [all_refs[int(index)] for index in selected]
        else:
            refs_path = partitions / "skew_hot.jsonl"
            if not refs_path.exists():
                raise FileNotFoundError("need skew_hot_routes.npy, indices.npz, or skew_hot.jsonl")
            refs = []
            for line in refs_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                meta_path = raw / item["chunk"]
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                request = next(entry for entry in meta["requests"] if entry["array_key"] == item["array_key"])
                refs.append((meta_path, request, item["decode_offset"]))
        routes = np.empty((len(refs), LAYERS, TOP_K), dtype=np.int16)
        by_chunk: dict[Path, list[tuple[int, dict, int]]] = {}
        for position, (meta_path, request, offset) in enumerate(refs):
            by_chunk.setdefault(meta_path, []).append((position, request, offset))
        for meta_path, entries in by_chunk.items():
            with np.load(meta_path.with_suffix(".npz")) as arrays:
                for position, request, offset in entries:
                    routes[position] = arrays[request["array_key"]][request["decode_start"] + offset]
        source = str((partitions / "skew_hot.jsonl").resolve() if not indices_path.exists() else indices_path.resolve())
    if routes.shape != (SOURCE_M, LAYERS, TOP_K) or routes.min() < 0 or routes.max() >= EXPERTS:
        raise ValueError(f"invalid route artifact shape/range: {routes.shape}")
    return routes, source


def largest_remainder(values: np.ndarray, target: int) -> np.ndarray:
    scaled = values.astype(np.float64) * (target / int(values.sum()))
    result = np.floor(scaled).astype(np.int64)
    remainder = target - int(result.sum())
    if remainder:
        order = np.argsort(-(scaled - result), kind="stable")
        result[order[:remainder]] += 1
    return result


def compact_anchors(loads: np.ndarray, mean: float) -> list[int]:
    lower, upper = int(loads.min()), int(loads.max())
    candidates = [lower, upper, int(np.floor(mean)), int(np.ceil(mean))]
    candidates.extend(int(round(value)) for value in np.quantile(loads, np.linspace(0.1, 0.9, 9)))
    candidates.extend(int(round(value)) for value in np.linspace(lower, upper, 11)[1:-1])
    candidates = sorted({min(upper, max(lower, value)) for value in candidates})
    mandatory = {lower, upper, int(np.floor(mean)), int(np.ceil(mean))}
    target = min(13, max(9, len(candidates)))
    chosen = set(mandatory)
    remaining = [value for value in candidates if value not in chosen]
    while len(chosen) < target and remaining:
        value = max(remaining, key=lambda x: (min(abs(x - y) for y in chosen), -x))
        chosen.add(value)
        remaining.remove(value)
    return sorted(chosen)


def build(routes: np.ndarray, source: str) -> tuple[dict[int, list[dict]], dict]:
    plans = {2: [], 3: []}
    summary = {
        "schema_version": 1,
        "source": source,
        "route_shape": list(routes.shape),
        "scaling": "deterministic largest remainder per layer to exactly 8*M",
        "frequencies_mhz": list(FREQS),
        "entries": [],
    }
    expert_counts = np.stack([np.bincount(layer.ravel(), minlength=EXPERTS) for layer in routes.transpose(1, 0, 2)])
    for ep in EPS:
        rank_counts = expert_counts.reshape(LAYERS, ep, EXPERTS // ep).sum(axis=2)
        gpu = 2 if ep in (16, 64) else 3
        for global_m in MS:
            scaled = np.stack([largest_remainder(layer, TOP_K * global_m) for layer in rank_counts])
            flat = scaled.ravel()
            mean = TOP_K * global_m / ep
            anchors = compact_anchors(flat, mean)
            for assignments in anchors:
                for freq in FREQS:
                    plans[gpu].append({
                        "virtual_ep": ep,
                        "global_m": global_m,
                        "rank_assignments": assignments,
                        "freq": freq,
                    })
            summary["entries"].append({
                "virtual_ep": ep,
                "global_m": global_m,
                "mean_rank_assignments": mean,
                "min_rank_assignments": int(flat.min()),
                "max_rank_assignments": int(flat.max()),
                "anchors": anchors,
                "coordinates": len(anchors) * len(FREQS),
            })
    summary["plans"] = {
        f"high_ep_gpu{gpu}.json": {
            "virtual_eps": [16, 64] if gpu == 2 else [32, 128],
            "coordinates": len(rows),
            "minimum_measurement_seconds": len(rows) * 3,
        }
        for gpu, rows in plans.items()
    }
    return plans, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, default=DEFAULT_PARTITIONS)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    routes, source = load_routes(args.partitions, args.raw)
    plans, summary = build(routes, source)
    args.output.mkdir(parents=True, exist_ok=True)
    for gpu, rows in plans.items():
        (args.output / f"high_ep_gpu{gpu}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (args.output / "high_ep_plan_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["plans"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
