from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("virtual_ep_optimize_v2", ROOT / "optimize_v2.py")
opt = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(opt)


def synthetic_rows(ep=2, global_m=100):
    rows = []
    for shard_bias in (0.0, 2.0):
        for freq in opt.MEASURED_FREQS:
            rows.append({"schema_version": opt.SCHEMA_VERSION, "status": "ok",
                         "record_type": "idle", "freq_mhz_locked": freq,
                         "average_power_w": 10.0 + freq / 1000 + shard_bias})
    for freq in opt.MEASURED_FREQS:
        for assignments in (100, 400, 700):
            rows.append({"schema_version": opt.SCHEMA_VERSION, "status": "ok",
                         "record_type": "expert_kernel", "virtual_ep": ep,
                         "global_m": global_m, "rank_assignments": assignments,
                         "freq_mhz_locked": freq,
                         "latency_cuda_us": (assignments / freq + 1) * 1000,
                         "energy_per_call_mj": assignments * freq / 1e6 + 1})
    return rows


def test_global_assignments_are_exactly_8m():
    values = opt.assignments_from_ratios(101, [4, 2, 1, 1])
    assert sum(values) == 808
    assert values == [404, 202, 101, 101]


def test_largest_remainder_is_deterministic():
    assert opt.assignments_from_ratios(1, [1, 1, 1]) == [3, 3, 2]


def test_explicit_ratio_count_must_match_ep():
    surface = opt.Surface(synthetic_rows())
    with pytest.raises(ValueError, match="exactly 2"):
        opt.optimize_scenario(surface, 2, 100, [1])


def test_same_m_assignment_interpolation():
    surface = opt.Surface(synthetic_rows())
    point = surface.predict(2, 100, 250, 450)
    assert point.latency_ms == pytest.approx(250 / 450 + 1)
    assert point.execution_energy_mj == pytest.approx(250 * 450 / 1e6 + 1)


def test_assignment_extrapolation_fails():
    surface = opt.Surface(synthetic_rows())
    with pytest.raises(ValueError, match="outside sampled same-M range"):
        surface.predict(2, 100, 99, 450)


def test_global_m_interpolation_fails():
    surface = opt.Surface(synthetic_rows())
    with pytest.raises(ValueError, match="no same-M surface"):
        surface.predict(2, 101, 400, 450)


def test_only_six_measured_frequencies_allowed():
    surface = opt.Surface(synthetic_rows())
    with pytest.raises(ValueError, match="frequency must be one of"):
        surface.predict(2, 100, 400, 500)


def test_idle_is_pooled_mean_min_max_across_shards():
    surface = opt.Surface(synthetic_rows())
    assert surface.predict(2, 100, 400, 450, "min").idle_power_w == 10.45
    assert surface.predict(2, 100, 400, 450, "mean").idle_power_w == 11.45
    assert surface.predict(2, 100, 400, 450, "max").idle_power_w == 12.45


def test_barrier_waiting_energy_formula():
    result = opt.evaluate([opt.Point(450, 2, 3, 10), opt.Point(690, 5, 4, 20)])
    assert result["barrier_tmax_ms"] == 5
    assert result["barrier_waiting_energy_mj"] == 30
    assert result["total_energy_mj"] == 37


def test_candidate_tmax_dp_matches_cartesian_exactly():
    options = [
        [opt.Point(f, latency + rank * .2, energy + rank, 10 + rank)
         for f, latency, energy in zip(opt.MEASURED_FREQS, [6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6])]
        for rank in range(3)
    ]
    dp, _ = opt.optimize_perrank(options, 10)
    brute = min((opt.evaluate(points) for points in itertools.product(*options)),
                key=lambda score: (score["total_energy_mj"], score["barrier_tmax_ms"],
                                   score["frequencies_mhz"]))
    assert dp == brute


def test_slo_is_expert_core_all1410():
    surface = opt.Surface(synthetic_rows())
    result = opt.optimize_scenario(surface, 2, 100, [1, 1], 1.25)
    assert result["rank_assignments"] == [400, 400]
    assert result["all1410"]["frequencies_mhz"] == [1410, 1410]
    assert result["expert_core_slo"]["slo_ms"] == pytest.approx(
        result["all1410"]["barrier_tmax_ms"] * 1.25)
    assert "no Pareto pruning" in result["search"]


def test_output_contains_idle_sensitivity(tmp_path):
    surface = opt.Surface(synthetic_rows())
    results = [opt.optimize_scenario(surface, 2, 100, [1, 1], 1, mode)
               for mode in ("mean", "min", "max")]
    json_path, tsv_path = tmp_path / "summary.json", tmp_path / "summary.tsv"
    opt.write_outputs(results, json_path, tsv_path)
    payload = json.loads(json_path.read_text())
    assert payload["frequencies_mhz"] == list(opt.MEASURED_FREQS)
    assert {row["idle_mode"] for row in payload["results"]} == {"mean", "min", "max"}
    assert "saving_vs_all1410_pct" in tsv_path.read_text().splitlines()[0]
