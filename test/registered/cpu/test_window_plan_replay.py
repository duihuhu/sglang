import json

import pytest
import torch

from sglang.srt.layers.moe.window_plan_replay import FrozenWindowPlanReplay


def _call(call_index, num_tokens, source=0):
    return {
        "token_window": call_index,
        "layer": 0,
        "call_index": call_index,
        "num_tokens": num_tokens,
        "replacements": [{"token_row": 0, "slot": 0, "source_expert": source, "target_expert": 2}],
    }


def plan(tmp_path, source=0, combined=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    requests = [{"request_id": "A", "calls": [_call(0, 3, source), _call(1, 1, source)]}]
    if combined:
        requests.append({"request_id": "B", "calls": [_call(0, 4), _call(1, 1)]})
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"kind": "offline_oracle_frozen_window_plan", "causal": False, "ep_size": 4, "passthrough_after_exhausted": combined, "requests": requests}))
    return path


def _apply(replay, num_tokens):
    logits = torch.zeros(num_tokens, 4)
    ids = torch.tensor([[0, 1]] * num_tokens, dtype=torch.int32)
    return replay.apply(0, logits, ids, renormalize=True)[0]


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_accepts_supported_virtual_ep_plans(tmp_path, ep):
    path = plan(tmp_path / str(ep))
    doc = json.loads(path.read_text()); doc["ep_size"] = ep; path.write_text(json.dumps(doc))
    assert FrozenWindowPlanReplay(str(path)).ep_size == ep


def test_rejects_unsupported_virtual_ep_plan(tmp_path):
    path = plan(tmp_path)
    doc = json.loads(path.read_text()); doc["ep_size"] = 16; path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="EP2/4/8"):
        FrozenWindowPlanReplay(str(path))


def test_replay_applies_by_identity_without_future_logits(tmp_path):
    replay = FrozenWindowPlanReplay(str(plan(tmp_path)))
    assert _apply(replay, 3)[0].tolist() == [2, 1]
    assert _apply(replay, 1).tolist() == [[2, 1]]
    replay.assert_consumed()


def test_stale_source_fails_closed(tmp_path):
    replay = FrozenWindowPlanReplay(str(plan(tmp_path, source=3)))
    assert _apply(replay, 3)[0].tolist() == [0, 1]


def test_call_shape_identity_rejected(tmp_path):
    replay = FrozenWindowPlanReplay(str(plan(tmp_path)))
    with pytest.raises(RuntimeError, match="identity mismatch"):
        _apply(replay, 2)


def test_combined_request_boundary_state_machine(tmp_path):
    replay = FrozenWindowPlanReplay(str(plan(tmp_path, combined=True)))
    assert _apply(replay, 3)[0].tolist() == [2, 1]  # A prefill
    assert _apply(replay, 1).tolist() == [[2, 1]]   # A planned decode
    assert _apply(replay, 1).tolist() == [[0, 1]]   # A exhausted passthrough
    assert _apply(replay, 1).tolist() == [[0, 1]]   # cannot consume B decode
    assert _apply(replay, 4)[0].tolist() == [2, 1]  # exact B prefill switches
    assert _apply(replay, 1).tolist() == [[2, 1]]   # B decode
    replay.assert_consumed()


def test_early_eos_switches_only_on_exact_next_prefill(tmp_path):
    replay = FrozenWindowPlanReplay(str(plan(tmp_path, combined=True)))
    _apply(replay, 3)
    assert _apply(replay, 4)[0].tolist() == [2, 1]
    assert _apply(replay, 1).tolist() == [[2, 1]]
    replay.assert_consumed()


def test_combined_plan_rejects_ambiguous_one_token_prefill(tmp_path):
    path = plan(tmp_path, combined=True)
    doc = json.loads(path.read_text()); doc["requests"][1]["calls"][0]["num_tokens"] = 1; path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="ambiguous one-token"):
        FrozenWindowPlanReplay(str(path))


def test_global_replay_reloads_when_plan_path_changes(tmp_path, monkeypatch):
    import sglang.srt.layers.moe.window_plan_replay as module
    first = plan(tmp_path / "first")
    second = plan(tmp_path / "second", source=3)
    module._REPLAY = None
    monkeypatch.setenv("SGLANG_WINDOW_ROUTING_PLAN", str(first))
    assert module.get_window_plan_replay().path == str(first.resolve())
    monkeypatch.setenv("SGLANG_WINDOW_ROUTING_PLAN", str(second))
    assert module.get_window_plan_replay().path == str(second.resolve())
    module._REPLAY = None


def test_zero_replacement_call_writes_consumption_telemetry(tmp_path, monkeypatch):
    path = plan(tmp_path)
    doc = json.loads(path.read_text())
    doc["requests"][0]["calls"][0]["replacements"] = []
    path.write_text(json.dumps(doc))
    telemetry = tmp_path / "telemetry.json"
    monkeypatch.setenv("SGLANG_WINDOW_ROUTING_TELEMETRY", str(telemetry))
    replay = FrozenWindowPlanReplay(str(path))
    _apply(replay, 3)
    _apply(replay, 1)
    replay.dump_telemetry()
    row = json.loads(telemetry.read_text())["requests"][0]
    assert row == {
        "request_id": "A",
        "attempted_replacements": 1,
        "actual_source_matches": 1,
        "consumed_calls": 2,
        "passthrough_calls": 1,
    }


def test_rejects_duplicate_token_target(tmp_path):
    path = plan(tmp_path)
    doc = json.loads(path.read_text())
    replacements = doc["requests"][0]["calls"][0]["replacements"]
    replacements.append({
        "token_row": 0, "slot": 1, "source_expert": 1, "target_expert": 2
    })
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="duplicate token-row/target-expert"):
        FrozenWindowPlanReplay(str(path))
