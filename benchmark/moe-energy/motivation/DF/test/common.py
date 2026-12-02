"""Pure helpers for the virtual-EP expert-kernel energy experiment."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = "virtual-ep-energy-v2"
VIRTUAL_EP_ACTIVE_LIMIT = {2: 64, 4: 32, 8: 16, 16: 8, 32: 4, 64: 2, 128: 1}
DEFAULT_LOADS = (64, 128, 256, 512, 1024, 2048, 4096)
DEFAULT_FREQS = (210, 450, 690, 930, 1170, 1410)
MIN_FORMAL_WINDOW_SECONDS = 3.0


def active_limit(virtual_ep: int) -> int:
    try:
        return VIRTUAL_EP_ACTIVE_LIMIT[virtual_ep]
    except KeyError as exc:
        raise ValueError("virtual_ep must be one of 2, 4, 8, 16, 32, 64, 128") from exc


def validate_matrix(
    virtual_eps: Iterable[int], loads: Iterable[int], active: Iterable[int],
    freqs: Iterable[int], min_seconds: float, dry_run: bool,
) -> None:
    eps, ms, acts, fs = map(list, (virtual_eps, loads, active, freqs))
    if not eps or not ms or not acts or not fs:
        raise ValueError("virtual-ep/load/active/freq axes must be non-empty")
    for ep in eps:
        active_limit(ep)
    if any(x <= 0 for x in ms + acts + fs):
        raise ValueError("load, active, and frequency values must be positive")
    if min_seconds < MIN_FORMAL_WINDOW_SECONDS and not dry_run:
        raise ValueError("formal energy windows must be at least 3 seconds")


def valid_points(virtual_eps, loads, active, freqs):
    """Yield the load/active/frequency surface, clipping A by virtual EP."""
    for ep in virtual_eps:
        limit = active_limit(ep)
        for load in loads:
            for count in active:
                if 8 <= count <= limit and count <= load * 8:
                    for freq in freqs:
                        yield (ep, load, count, freq)


def cyclic_topk_ids(num_tokens: int, active_experts: int, top_k: int = 8):
    """Dependency-free expected routing IDs, useful for dry-run and tests."""
    if num_tokens <= 0 or active_experts <= 0 or top_k <= 0:
        raise ValueError("routing dimensions must be positive")
    if active_experts < top_k:
        raise ValueError("active_experts must be at least top_k")
    return [
        [(token * top_k + slot) % active_experts for slot in range(top_k)]
        for token in range(num_tokens)
    ]


def result_key(row: dict) -> tuple:
    kind = row.get("record_type")
    if kind == "idle":
        return (kind, row.get("freq_mhz_requested"))
    return (
        kind, row.get("virtual_ep"), row.get("load_tokens"),
        row.get("active_experts"), row.get("freq_mhz_requested"),
    )


def read_completed(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if row.get("status") == "ok":
                done.add(result_key(row))
    return done


def append_jsonl(stream, row: dict) -> None:
    """Append one crash-durable JSONL record."""
    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def repeats_for_window(seconds_per_call: float, requested: int, min_seconds: float) -> int:
    if seconds_per_call <= 0 or requested <= 0 or min_seconds <= 0:
        raise ValueError("timing inputs must be positive")
    return max(requested, math.ceil(min_seconds / seconds_per_call))


def sparse_rank_topk_ids(global_m: int, rank_assignments: int, num_local_experts: int, top_k: int = 8):
    """Build [global_m, top_k] IDs with exactly rank_assignments valid slots.

    Valid assignments cycle through local expert IDs; all remaining slots use
    Triton MoE's dropped-assignment sentinel, -1.
    """
    if global_m <= 0 or num_local_experts <= 0 or top_k <= 0:
        raise ValueError("global_m, num_local_experts, and top_k must be positive")
    capacity = global_m * top_k
    if not 0 <= rank_assignments <= capacity:
        raise ValueError(f"rank_assignments must be in [0, {capacity}]")
    flat = [i % num_local_experts for i in range(rank_assignments)]
    flat.extend([-1] * (capacity - rank_assignments))
    return [flat[i:i + top_k] for i in range(0, capacity, top_k)]


def validate_rank_matrix(virtual_eps, global_ms, rank_assignments, freqs, min_seconds, dry_run):
    eps, ms, loads, fs = map(list, (virtual_eps, global_ms, rank_assignments, freqs))
    if not eps or not ms or not loads or not fs:
        raise ValueError("virtual-ep/global-m/rank-assignments/freq axes must be non-empty")
    for ep in eps:
        active_limit(ep)
    if any(x <= 0 for x in eps + ms + fs) or any(x < 0 for x in loads):
        raise ValueError("virtual EP, global M, frequencies must be positive; assignments nonnegative")
    for m in ms:
        for load in loads:
            if load > m * 8:
                raise ValueError(f"rank_assignments={load} exceeds global_m*8={m * 8}")
    if min_seconds < MIN_FORMAL_WINDOW_SECONDS and not dry_run:
        raise ValueError("formal energy windows must be at least 3 seconds")


def rank_points(virtual_eps, global_ms, rank_assignments, freqs):
    for ep in virtual_eps:
        for global_m in global_ms:
            for assignments in rank_assignments:
                if assignments <= global_m * 8:
                    for freq in freqs:
                        yield ep, global_m, assignments, freq
