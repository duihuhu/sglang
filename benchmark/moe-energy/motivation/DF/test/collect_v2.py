#!/usr/bin/env python3
"""Collect single-GPU virtual-EP energy with physically local expert weights."""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE_LIB = HERE.parents[2] / "exp/shared/profiling-lib"
REPO_ROOT = next(p for p in HERE.parents if (p / "python/sglang").is_dir())
sys.path[:0] = [str(REPO_ROOT / "python"), str(PROFILE_LIB), str(HERE)]

from common import (  # noqa: E402
    DEFAULT_FREQS,
    MIN_FORMAL_WINDOW_SECONDS,
    SCHEMA_VERSION,
    active_limit,
    append_jsonl,
    rank_points,
    repeats_for_window,
    sparse_rank_topk_ids,
    validate_rank_matrix,
)

DEFAULT_MODEL = "/models/Qwen3-30B-A3B"
TOP_K = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=HERE / "results-v2.jsonl")
    parser.add_argument("--virtual-ep", type=int, nargs="+", default=None)
    parser.add_argument(
        "--global-m", type=int, nargs="+", default=None,
        help="Global token rows M; hidden states always have shape [global_M, H].",
    )
    parser.add_argument(
        "--rank-assignments", type=int, nargs="+", default=None,
        help="Exact number L of valid local-expert slots among global_M*8; remaining IDs are -1.",
    )
    parser.add_argument("--freqs", type=int, nargs="+", default=None)
    parser.add_argument(
        "--coordinate-plan", type=Path,
        help="JSON array (or JSONL) of explicit virtual_ep/global_m/rank_assignments/freq coordinates.",
    )
    parser.add_argument(
        "--skip-idle", action="store_true",
        help="Do not measure one idle row per requested/plan frequency.",
    )
    parser.add_argument("--layer-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--probe-repeat", type=int, default=20)
    parser.add_argument("--min-measure-seconds", type=float, default=3.0)
    parser.add_argument("--idle-seconds", type=float, default=3.0)
    parser.add_argument("--clock-settle-seconds", type=float, default=0.1)
    parser.add_argument("--clock-sample-interval-ms", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _regular_axes(args):
    return (
        args.virtual_ep if args.virtual_ep is not None else [2, 4, 8],
        args.global_m if args.global_m is not None else [64, 128, 256, 512, 1024],
        args.rank_assignments if args.rank_assignments is not None else [64, 128, 256, 512],
        args.freqs if args.freqs is not None else list(DEFAULT_FREQS),
    )


def load_coordinate_plan(path: Path) -> list[dict]:
    """Load and strictly validate explicit coordinates from JSON or JSONL."""
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
        entries = payload if isinstance(payload, list) else [payload]
    except json.JSONDecodeError:
        entries = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid coordinate plan JSONL line {line_number}") from exc
    if not entries:
        raise ValueError("coordinate plan must contain at least one coordinate")

    required = {"virtual_ep", "global_m", "rank_assignments", "freq"}
    coordinates = []
    seen = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != required:
            raise ValueError(
                f"coordinate {index} must contain exactly {sorted(required)}"
            )
        if any(isinstance(entry[key], bool) or not isinstance(entry[key], int) for key in required):
            raise ValueError(f"coordinate {index} values must be integers")
        ep, global_m = entry["virtual_ep"], entry["global_m"]
        assignments, freq = entry["rank_assignments"], entry["freq"]
        active_limit(ep)
        if global_m <= 0 or freq <= 0:
            raise ValueError(f"coordinate {index} global_m and freq must be positive")
        if not 0 <= assignments <= global_m * TOP_K:
            raise ValueError(
                f"coordinate {index} rank_assignments must be in [0, {global_m * TOP_K}]"
            )
        key = (ep, global_m, assignments, freq)
        if key in seen:
            raise ValueError(f"duplicate coordinate at index {index}: {key}")
        seen.add(key)
        coordinates.append({
            "record_type": "expert_kernel", "virtual_ep": ep,
            "global_m": global_m, "rank_assignments": assignments,
            "freq_mhz_requested": freq,
        })
    return coordinates


def planned_rows(args) -> list[dict]:
    axis_values_supplied = any(
        value is not None
        for value in (args.virtual_ep, args.global_m, args.rank_assignments, args.freqs)
    )
    if args.coordinate_plan is not None:
        if axis_values_supplied:
            raise ValueError("--coordinate-plan cannot be combined with ordinary axes")
        kernels = load_coordinate_plan(args.coordinate_plan)
        frequencies = list(dict.fromkeys(row["freq_mhz_requested"] for row in kernels))
    else:
        virtual_eps, global_ms, assignments, frequencies = _regular_axes(args)
        validate_rank_matrix(virtual_eps, global_ms, assignments, frequencies,
                             args.min_measure_seconds, args.dry_run)
        kernels = [
            {
                "record_type": "expert_kernel", "virtual_ep": ep,
                "global_m": global_m, "rank_assignments": count,
                "freq_mhz_requested": freq,
            }
            for ep, global_m, count, freq in rank_points(
                virtual_eps, global_ms, assignments, frequencies
            )
        ]
    idle = [] if args.skip_idle else [
        {"record_type": "idle", "freq_mhz_requested": freq}
        for freq in frequencies
    ]
    return idle + kernels


def result_key(row: dict) -> tuple:
    if row.get("record_type") == "idle":
        return ("idle", row.get("freq_mhz_requested"))
    return (
        "expert_kernel", row.get("virtual_ep"), row.get("global_m"),
        row.get("rank_assignments"), row.get("freq_mhz_requested"),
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
            if row.get("schema_version") == SCHEMA_VERSION and row.get("status") == "ok":
                done.add(result_key(row))
    return done


def observed_clock(ctrl) -> int:
    return int(ctrl.nvml.nvmlDeviceGetClockInfo(ctrl.handle, ctrl.nvml.NVML_CLOCK_SM))


def lock_clock(ctrl, requested: int, settle_seconds: float) -> dict:
    snapped = ctrl.snap(requested)
    ctrl.lock(snapped)
    time.sleep(settle_seconds)
    return {
        "freq_mhz_requested": requested,
        "freq_mhz_locked": snapped,
        "freq_mhz_observed_before": observed_clock(ctrl),
    }


def idle_measurement(ctrl, seconds: float) -> dict:
    before = ctrl.energy_mj()
    start_ns = time.perf_counter_ns()
    time.sleep(seconds)
    elapsed_s = (time.perf_counter_ns() - start_ns) / 1e9
    energy_mj = ctrl.energy_mj() - before
    return {
        "elapsed_seconds": elapsed_s,
        "energy_total_mj": energy_mj,
        "average_power_w": energy_mj / elapsed_s / 1000.0,
        "measurement_boundary": "NVML energy counter -> sleep(no kernel) -> NVML energy counter",
    }


def make_local_expert_weights(experts, num_local_experts: int):
    """Copy an owning, contiguous prefix; never mutate/rebind the loaded model."""
    import torch

    if not (0 < num_local_experts <= int(experts.w13_weight.shape[0])):
        raise ValueError("local expert count exceeds loaded weight expert dimension")
    w13 = experts.w13_weight.detach()[:num_local_experts].clone().contiguous()
    w2 = experts.w2_weight.detach()[:num_local_experts].clone().contiguous()
    assert w13.shape[0] == w2.shape[0] == num_local_experts
    assert w13.untyped_storage().data_ptr() != experts.w13_weight.untyped_storage().data_ptr()
    assert w2.untyped_storage().data_ptr() != experts.w2_weight.untyped_storage().data_ptr()
    return w13, w2


def make_runner_config(experts, num_local_experts: int):
    config = dataclasses.replace(
        experts.moe_runner_config,
        num_experts=num_local_experts,
        num_local_experts=num_local_experts,
        inplace=False,
        no_combine=False,
    )
    assert config.num_experts == config.num_local_experts == num_local_experts
    return config


def make_sparse_inputs(hidden_size: int, global_m: int, rank_assignments: int,
                       num_local_experts: int, device, seed: int):
    import torch
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    generator = torch.Generator(device=device).manual_seed(seed)
    hidden = torch.randn(global_m, hidden_size, device=device, dtype=torch.bfloat16,
                         generator=generator)
    ids = torch.tensor(
        sparse_rank_topk_ids(global_m, rank_assignments, num_local_experts, TOP_K),
        device=device, dtype=torch.int32,
    )
    weights = torch.ones((global_m, TOP_K), device=device, dtype=torch.float32)
    logits = torch.empty((global_m, 0), device=device, dtype=torch.float32)
    assert ids.shape == weights.shape == (global_m, TOP_K)
    assert ids.dtype == torch.int32
    assert int(((ids >= 0) & (ids < num_local_experts)).sum().item()) == rank_assignments
    assert bool(((ids == -1) | ((ids >= 0) & (ids < num_local_experts))).all().item())
    return hidden, StandardTopKOutput(weights, ids, logits), ids


def run_sparse_fused_experts(hidden, topk, w13, w2, config):
    """Execute Triton fused MoE with explicit filtering for -1 assignments.

    The public fused_experts wrapper enables filtering only when global E differs
    from local E. Here both must truthfully equal the physical weight E, so call
    its out-of-place implementation with filter_expert=True explicitly.
    """
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts

    assert w13.shape[0] == w2.shape[0] == config.num_experts == config.num_local_experts
    return outplace_fused_experts(
        hidden, w13, w2, topk.topk_weights, topk.topk_ids,
        activation=config.activation,
        is_gated=config.is_gated,
        apply_router_weight_on_input=config.apply_router_weight_on_input,
        no_combine=False,
        routed_scaling_factor=config.routed_scaling_factor,
        gemm1_alpha=config.gemm1_alpha,
        gemm1_limit=config.gemm1_clamp_limit,
        filter_expert=True,
        swiglu_limit=config.swiglu_limit,
        gate_up_interleaved=config.gate_up_interleaved,
    )


def summarize_clock_samples(samples: list[int], locked_mhz: int, errors: int = 0) -> dict:
    count = len(samples)
    exact = sum(value == locked_mhz for value in samples)
    within = sum(abs(value - locked_mhz) <= 15 for value in samples)
    return {
        "samples_mhz": samples,
        "sample_count": count,
        "sample_errors": errors,
        "min_mhz": min(samples) if samples else None,
        "max_mhz": max(samples) if samples else None,
        "median_mhz": statistics.median(samples) if samples else None,
        "p50_mhz": statistics.median(samples) if samples else None,
        "exact_fraction": exact / count if count else None,
        "within_15mhz_fraction": within / count if count else None,
        "locked_clock_within_15mhz_entire_window": bool(samples) and within == count,
    }


class ClockSampler:
    """Best-effort, read-only NVML SM-clock sampler for an energy window."""

    def __init__(self, ctrl, locked_mhz: int, interval_ms: float, nvml_lock=None):
        if interval_ms <= 0:
            raise ValueError("clock sample interval must be positive")
        self.ctrl = ctrl
        self.locked_mhz = locked_mhz
        self.interval_s = interval_ms / 1000.0
        self.nvml_lock = nvml_lock or threading.Lock()
        self.samples: list[int] = []
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nvml-sm-clock-sampler", daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                with self.nvml_lock:
                    self.samples.append(observed_clock(self.ctrl))
            except Exception:
                self.errors += 1
            if self._stop.wait(self.interval_s):
                break

    def start(self):
        self._thread.start()

    def stop_and_join(self) -> dict:
        self._stop.set()
        self._thread.join()
        return summarize_clock_samples(self.samples, self.locked_mhz, self.errors)


def measure_kernel(call, ctrl, warmup, repeat, probe_repeat, min_seconds,
                   locked_mhz, clock_sample_interval_ms):
    """Measure only run_sparse_fused_experts over copied local weights."""
    import torch

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    probe_start = time.perf_counter()
    for _ in range(probe_repeat):
        call()
    torch.cuda.synchronize()
    per_call_s = (time.perf_counter() - probe_start) / probe_repeat
    actual_repeat = repeats_for_window(per_call_s, repeat, min_seconds)

    start_event, end_event = torch.cuda.Event(True), torch.cuda.Event(True)
    # Serialize all NVML calls sharing this controller/handle. The sampler remains
    # active across both energy boundaries without calling NVML concurrently.
    nvml_lock = threading.Lock()
    with nvml_lock:
        energy_before = ctrl.energy_mj()
    sampler = ClockSampler(ctrl, locked_mhz, clock_sample_interval_ms, nvml_lock)
    wall_start_ns = time.perf_counter_ns()
    sampler.start()
    try:
        start_event.record()
        completed = 0
        while True:
            for _ in range(actual_repeat - completed):
                call()
            completed = actual_repeat
            torch.cuda.synchronize()
            wall_s = (time.perf_counter_ns() - wall_start_ns) / 1e9
            if wall_s >= min_seconds:
                break
            actual_repeat += max(
                1, repeats_for_window(wall_s / completed, 1, min_seconds - wall_s)
            )
        end_event.record()
        torch.cuda.synchronize()
        wall_s = (time.perf_counter_ns() - wall_start_ns) / 1e9
        with nvml_lock:
            energy_after = ctrl.energy_mj()
    finally:
        clock_window = sampler.stop_and_join()
    energy_mj = energy_after - energy_before
    return {
        "actual_repeat": actual_repeat,
        "measurement_seconds": wall_s,
        "latency_cuda_us": start_event.elapsed_time(end_event) * 1000 / actual_repeat,
        "latency_wall_us": wall_s * 1e6 / actual_repeat,
        "energy_total_mj": energy_mj,
        "energy_per_call_mj": energy_mj / actual_repeat,
        "average_power_w": energy_mj / wall_s / 1000.0,
        "sm_clock_window": clock_window,
        "kernel_boundary": "run_sparse_fused_experts: Triton outplace_fused_experts on copied E_local weights only",
        "excluded": ["layernorm", "gate", "topk", "dispatch", "combine", "allreduce"],
    }


def load_single_gpu_runner(model_path: str):
    from profile_utils import load_runner
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.server_args import PortArgs, ServerArgs

    overrides = dict(model_path=model_path, tp_size=1, ep_size=1, dp_size=1,
                     nnodes=1, node_rank=0, base_gpu_id=0, gpu_id_step=1,
                     moe_runner_backend="triton", moe_a2a_backend="none",
                     disable_custom_all_reduce=True,
                     cuda_graph_backend_decode="disabled",
                     cuda_graph_backend_prefill="disabled")
    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    defaults = parser.parse_args(["--model-path", model_path])
    for key, value in overrides.items():
        setattr(defaults, key, value)
    server_args = ServerArgs.from_cli_args(defaults)
    _set_envs_and_config(server_args)
    initialize_moe_config(server_args)
    return server_args, load_runner(server_args, PortArgs.init_new(server_args), 0, 0)


def run(args) -> int:
    if args.clock_sample_interval_ms <= 0:
        raise ValueError("--clock-sample-interval-ms must be positive")
    if not args.dry_run and args.min_measure_seconds < MIN_FORMAL_WINDOW_SECONDS:
        raise ValueError("formal energy windows must be at least 3 seconds")
    if not args.dry_run and args.idle_seconds < MIN_FORMAL_WINDOW_SECONDS and not args.skip_idle:
        raise ValueError("formal idle windows must be at least 3 seconds")
    plan = planned_rows(args)
    requested_eps = {row["virtual_ep"] for row in plan if row["record_type"] == "expert_kernel"}
    if args.dry_run:
        print(json.dumps({"schema_version": SCHEMA_VERSION, "dry_run": True,
                          "rows": len(plan), "plan": plan}, indent=2))
        return 0

    import torch
    from profile_utils import NvmlController, stable_seed
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    server_args, runner = load_single_gpu_runner(args.model_path)
    layer = runner.model.model.layers[args.layer_id]
    source = layer.mlp.experts
    if int(source.w13_weight.shape[0]) < max(active_limit(ep) for ep in requested_eps):
        raise RuntimeError("loaded layer does not contain the requested expert prefix")
    if int(layer.mlp.topk.topk_config.top_k) != TOP_K:
        raise RuntimeError("collector requires router Top-K=8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = read_completed(args.output)
    stream = args.output.open("a", buffering=1, encoding="utf-8")
    ctrl = NvmlController(0)
    local_cache = {}
    try:
        for item in plan:
            if result_key(item) in done:
                continue
            telemetry = lock_clock(ctrl, item["freq_mhz_requested"], args.clock_settle_seconds)
            try:
                base = {"schema_version": SCHEMA_VERSION, "status": "ok", **item,
                        **telemetry, "gpu": 0, "model": server_args.model_path,
                        "layer_id": args.layer_id,
                        "parallelism": {"tp": 1, "ep": 1, "dp": 1}}
                if item["record_type"] == "idle":
                    measured = idle_measurement(ctrl, args.idle_seconds)
                else:
                    e_local = active_limit(item["virtual_ep"])
                    if e_local not in local_cache:
                        local_cache[e_local] = (
                            *make_local_expert_weights(source, e_local),
                            make_runner_config(source, e_local),
                        )
                    w13, w2, config = local_cache[e_local]
                    assert w13.shape[0] == w2.shape[0] == e_local
                    assert config.num_experts == config.num_local_experts == e_local
                    seed = stable_seed(args.seed, item["virtual_ep"],
                                       item["global_m"], item["rank_assignments"])
                    with torch.no_grad(), forward_context(ForwardContext(attn_backend=runner.attn_backend)):
                        hidden, topk, ids = make_sparse_inputs(
                            source.hidden_size, item["global_m"], item["rank_assignments"],
                            e_local, runner.device, seed,
                        )
                        call = lambda: run_sparse_fused_experts(hidden, topk, w13, w2, config)
                        measured = measure_kernel(
                            call, ctrl, args.warmup, args.repeat, args.probe_repeat,
                            args.min_measure_seconds, telemetry["freq_mhz_locked"],
                            args.clock_sample_interval_ms,
                        )
                    counts = torch.bincount(ids[ids >= 0], minlength=e_local).cpu().tolist()
                    base.update({
                        "seed": seed, "router_top_k": TOP_K,
                        "num_valid_assignments": int((ids >= 0).sum().item()),
                        "num_invalid_assignments": int((ids == -1).sum().item()),
                        "expert_counts": counts,
                        "virtual_ep_semantics": "physical copied prefix of layer-0 experts on one GPU",
                        "weight_expert_dim": {"w13": int(w13.shape[0]), "w2": int(w2.shape[0])},
                        "runner_config": {"num_experts": config.num_experts,
                                          "num_local_experts": config.num_local_experts},
                        "invalid_expert_id": -1,
                        "filter_expert": True,
                    })
                    del hidden, topk, ids, call
                base.update(measured)
                base["freq_mhz_observed_after"] = observed_clock(ctrl)
                append_jsonl(stream, base)
                done.add(result_key(base))
                print(json.dumps(base, sort_keys=True))
            finally:
                ctrl.unlock()
    except KeyboardInterrupt:
        return 130
    finally:
        stream.close()
        ctrl.close()
        from sglang.srt.distributed.parallel_state import destroy_distributed_environment
        destroy_distributed_environment()
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.warmup < 0 or args.repeat <= 0 or args.probe_repeat <= 0:
        raise ValueError("warmup must be nonnegative; repeats must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
