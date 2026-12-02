from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import active_limit, sparse_rank_topk_ids, validate_rank_matrix  # noqa: E402

spec = importlib.util.spec_from_file_location("virtual_ep_collect_v2", ROOT / "collect_v2.py")
collect = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(collect)


def test_profile_utils_path_targets_existing_profiling_lib():
    expected = ROOT.parents[2] / "exp/shared/profiling-lib"
    assert collect.PROFILE_LIB == expected
    assert (collect.PROFILE_LIB / "profile_utils.py").is_file()
    assert str(expected) in sys.path


def test_high_ep_active_limits_and_invalid_ep():
    assert {ep: active_limit(ep) for ep in (16, 32, 64, 128)} == {16: 8, 32: 4, 64: 2, 128: 1}
    with pytest.raises(ValueError, match="virtual_ep"):
        active_limit(3)


@pytest.mark.parametrize("ep,local_experts", [(16, 8), (32, 4), (64, 2), (128, 1)])
def test_coordinate_plan_accepts_high_ep(tmp_path, ep, local_experts):
    path = tmp_path / f"ep{ep}.json"
    path.write_text(json.dumps([{
        "virtual_ep": ep, "global_m": 1, "rank_assignments": local_experts, "freq": 450,
    }]))
    rows = collect.load_coordinate_plan(path)
    assert rows[0]["virtual_ep"] == ep



def test_high_ep_active_limits_and_invalid_ep():
    assert {ep: active_limit(ep) for ep in (16, 32, 64, 128)} == {16: 8, 32: 4, 64: 2, 128: 1}
    with pytest.raises(ValueError, match="virtual_ep"):
        active_limit(3)


@pytest.mark.parametrize("ep,local_experts", [(16, 8), (32, 4), (64, 2), (128, 1)])
def test_coordinate_plan_accepts_high_ep(tmp_path, ep, local_experts):
    path = tmp_path / f"ep{ep}.json"
    path.write_text(json.dumps([{
        "virtual_ep": ep, "global_m": 1, "rank_assignments": local_experts, "freq": 450,
    }]))
    rows = collect.load_coordinate_plan(path)
    assert rows[0]["virtual_ep"] == ep

def test_sparse_ids_have_exact_assignment_count_and_shape():
    ids = sparse_rank_topk_ids(5, 13, 4)
    flat = [value for row in ids for value in row]
    assert len(ids) == 5 and all(len(row) == 8 for row in ids)
    assert sum(value >= 0 for value in flat) == 13
    assert sum(value == -1 for value in flat) == 27
    assert set(flat) <= {-1, 0, 1, 2, 3}


def test_rank_assignments_must_fit_global_top8_slots():
    validate_rank_matrix([8], [2], [0, 16], [1410], 0.01, True)
    with pytest.raises(ValueError, match="exceeds"):
        validate_rank_matrix([8], [2], [17], [1410], 0.01, True)


def test_cli_and_dry_run_use_new_axes(capsys):
    args = collect.build_parser().parse_args([
        "--dry-run", "--virtual-ep", "8", "--global-m", "4",
        "--rank-assignments", "7", "--freqs", "1410",
        "--min-measure-seconds", "0.01",
    ])
    assert collect.run(args) == 0
    payload = json.loads(capsys.readouterr().out)
    row = next(x for x in payload["plan"] if x["record_type"] == "expert_kernel")
    assert row["global_m"] == 4 and row["rank_assignments"] == 7
    assert "load_tokens" not in row and "active_experts" not in row


@pytest.mark.parametrize("local_experts", [8, 4, 2, 1])
def test_fake_weight_prefix_is_owned_and_exact_expert_dim(local_experts):
    torch = pytest.importorskip("torch")
    source = SimpleNamespace(
        w13_weight=torch.arange(128 * 6).reshape(128, 2, 3),
        w2_weight=torch.arange(128 * 6).reshape(128, 3, 2),
    )
    w13, w2 = collect.make_local_expert_weights(source, local_experts)
    assert w13.shape[0] == w2.shape[0] == local_experts
    assert w13.untyped_storage().data_ptr() != source.w13_weight.untyped_storage().data_ptr()
    source.w13_weight[0, 0, 0] = -1
    assert w13[0, 0, 0].item() == 0


@pytest.mark.parametrize("local_experts", [8, 4, 2, 1])
def test_runner_config_sets_both_counts_without_mutating_source(local_experts):
    @dataclass
    class Config:
        num_experts: int
        num_local_experts: int
        inplace: bool
        no_combine: bool
    original = Config(128, 128, True, False)
    config = collect.make_runner_config(SimpleNamespace(moe_runner_config=original), local_experts)
    assert (config.num_experts, config.num_local_experts, config.inplace) == (
        local_experts, local_experts, False,
    )
    assert (original.num_experts, original.num_local_experts, original.inplace) == (128, 128, True)


def test_make_sparse_inputs_uses_int32_ids_on_cpu(monkeypatch):
    torch = pytest.importorskip("torch")

    class StandardTopKOutput:
        def __init__(self, weights, ids, logits):
            self.topk_weights = weights
            self.topk_ids = ids
            self.router_logits = logits

    real_import = builtins.__import__

    def import_with_fake_topk(name, *args, **kwargs):
        if name == "sglang.srt.layers.moe.topk":
            return SimpleNamespace(StandardTopKOutput=StandardTopKOutput)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_fake_topk)
    _, topk, ids = collect.make_sparse_inputs(4, 3, 7, 1, "cpu", seed=1)

    assert ids.dtype == torch.int32
    assert topk.topk_ids.dtype == torch.int32


def test_ast_kernel_path_is_local_and_sparse_aware():
    source = ast.unparse(ast.parse((ROOT / "collect_v2.py").read_text()))
    assert "outplace_fused_experts" in source
    assert "filter_expert=True" in source
    assert "experts.run_moe_core" not in source
    assert "w13.shape[0] == w2.shape[0] == config.num_experts == config.num_local_experts" in source
    assert "weight_expert_dim" in source and "runner_config" in source
    assert "dtype=torch.int32" in source
    assert "ids.dtype == torch.int32" in source



def _plan_args(path, *extra):
    return collect.build_parser().parse_args([
        "--dry-run", "--coordinate-plan", str(path), *extra,
    ])


def test_coordinate_plan_json_is_explicit_and_adds_unique_idle(tmp_path, capsys):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([
        {"virtual_ep": 2, "global_m": 4, "rank_assignments": 7, "freq": 690},
        {"virtual_ep": 8, "global_m": 8, "rank_assignments": 64, "freq": 690},
        {"virtual_ep": 4, "global_m": 2, "rank_assignments": 0, "freq": 930},
    ]))
    assert collect.run(_plan_args(path)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 5
    assert [row["freq_mhz_requested"] for row in payload["plan"][:2]] == [690, 930]
    assert payload["plan"][2]["rank_assignments"] == 7


def test_coordinate_plan_jsonl_and_skip_idle(tmp_path):
    path = tmp_path / "plan.jsonl"
    path.write_text(
        '{"virtual_ep":2,"global_m":1,"rank_assignments":8,"freq":450}\n'
        '{"virtual_ep":4,"global_m":2,"rank_assignments":9,"freq":690}\n'
    )
    rows = collect.planned_rows(_plan_args(path, "--skip-idle"))
    assert len(rows) == 2
    assert all(row["record_type"] == "expert_kernel" for row in rows)


def test_coordinate_plan_rejects_axes_and_duplicate_coordinates(tmp_path):
    path = tmp_path / "plan.json"
    coordinate = {"virtual_ep": 2, "global_m": 1, "rank_assignments": 1, "freq": 450}
    path.write_text(json.dumps([coordinate, coordinate]))
    with pytest.raises(ValueError, match="cannot be combined"):
        collect.planned_rows(_plan_args(path, "--freqs", "450"))
    with pytest.raises(ValueError, match="duplicate coordinate"):
        collect.planned_rows(_plan_args(path))


@pytest.mark.parametrize(
    "coordinate, message",
    [
        ({"virtual_ep": 3, "global_m": 1, "rank_assignments": 1, "freq": 450}, "virtual_ep"),
        ({"virtual_ep": 2, "global_m": 0, "rank_assignments": 0, "freq": 450}, "global_m"),
        ({"virtual_ep": 2, "global_m": 1, "rank_assignments": 9, "freq": 450}, "rank_assignments"),
        ({"virtual_ep": 2, "global_m": 1, "rank_assignments": 1, "freq": 0}, "freq"),
    ],
)
def test_coordinate_plan_strictly_validates_each_dimension(tmp_path, coordinate, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([coordinate]))
    with pytest.raises(ValueError, match=message):
        collect.load_coordinate_plan(path)


def test_coordinate_plan_requires_exact_integer_fields(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{
        "virtual_ep": 2, "global_m": 1, "rank_assignments": True,
        "freq": 450, "unexpected": 1,
    }]))
    with pytest.raises(ValueError, match="exactly"):
        collect.load_coordinate_plan(path)


def test_clock_summary_records_distribution_and_lock_quality():
    result = collect.summarize_clock_samples([690, 675, 705, 700], 690, errors=2)
    assert result["samples_mhz"] == [690, 675, 705, 700]
    assert result["min_mhz"] == 675 and result["max_mhz"] == 705
    assert result["median_mhz"] == result["p50_mhz"] == 695
    assert result["exact_fraction"] == pytest.approx(0.25)
    assert result["within_15mhz_fraction"] == 1.0
    assert result["locked_clock_within_15mhz_entire_window"] is True
    assert result["sample_errors"] == 2


def test_clock_sampler_swallows_nvml_errors_and_joins(monkeypatch):
    calls = iter([RuntimeError("nvml read failed"), 1410, 1395])

    def fake_observed_clock(_ctrl):
        value = next(calls, 1410)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(collect, "observed_clock", fake_observed_clock)
    sampler = collect.ClockSampler(object(), 1410, 1)
    sampler.start()
    import time
    time.sleep(0.01)
    result = sampler.stop_and_join()
    assert not sampler._thread.is_alive()
    assert result["sample_errors"] == 1
    assert result["sample_count"] >= 2
    assert result["locked_clock_within_15mhz_entire_window"] is True


def test_clock_sample_interval_must_be_positive():
    args = collect.build_parser().parse_args([
        "--dry-run", "--clock-sample-interval-ms", "0",
    ])
    with pytest.raises(ValueError, match="must be positive"):
        collect.run(args)
