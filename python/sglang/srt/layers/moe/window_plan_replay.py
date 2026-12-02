"""Profiling-only frozen window-routing plan replay.

Enabled only by ``SGLANG_WINDOW_ROUTING_PLAN``. The plan is loaded once before
inference and replayed in declared request/call/layer order. No routing
optimization or CPU transfer occurs on the CUDA hot path.
"""
from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


@dataclass(frozen=True)
class _Call:
    request_id: str
    token_window: int
    layer: int
    call_index: int
    num_tokens: int
    rows: tuple[int, ...]
    slots: tuple[int, ...]
    sources: tuple[int, ...]
    targets: tuple[int, ...]


class FrozenWindowPlanReplay:
    def __init__(self, path: str):
        doc = json.loads(Path(path).read_text())
        if doc.get("kind") != "offline_oracle_frozen_window_plan":
            raise ValueError("SGLANG_WINDOW_ROUTING_PLAN has unsupported kind")
        if doc.get("causal") is not False:
            raise ValueError("frozen offline plan must explicitly declare causal=false")
        ep_size = int(doc.get("ep_size", -1))
        if ep_size not in (2, 4, 8):
            raise ValueError("frozen window replay accepts virtual EP2/4/8 plans only")
        self.ep_size = ep_size
        self.path = str(Path(path).resolve())
        self.telemetry_path = os.getenv("SGLANG_WINDOW_ROUTING_TELEMETRY")
        self._attempted: dict[str, int] = {}
        self._accepted: dict[str, list[torch.Tensor]] = {}
        self._consumed_calls: dict[str, int] = {}
        self._passthrough_calls: dict[str, int] = {}
        self._telemetry_dirty = False
        if self.telemetry_path:
            atexit.register(self.dump_telemetry)
        self.passthrough_after_exhausted = bool(doc.get("passthrough_after_exhausted", False))
        self._requests: dict[int, list[tuple[str, list[_Call]]]] = {}
        self._request_cursor: dict[int, int] = {}
        self._call_cursor: dict[int, int] = {}
        self._device: dict[
            tuple[int, int, int, torch.device], tuple[torch.Tensor, ...]
        ] = {}
        requests = doc.get("requests")
        if not isinstance(requests, list) or not requests:
            raise ValueError("frozen plan requires non-empty requests")
        for request in requests:
            rid = str(request["request_id"])
            for raw in request.get("calls", []):
                replacements = raw.get("replacements", [])
                call = _Call(
                    request_id=rid,
                    token_window=int(raw["token_window"]),
                    layer=int(raw["layer"]),
                    call_index=int(raw["call_index"]),
                    num_tokens=int(raw["num_tokens"]),
                    rows=tuple(int(x["token_row"]) for x in replacements),
                    slots=tuple(int(x["slot"]) for x in replacements),
                    sources=tuple(int(x["source_expert"]) for x in replacements),
                    targets=tuple(int(x["target_expert"]) for x in replacements),
                )
                if not all(0 <= r < call.num_tokens for r in call.rows):
                    raise ValueError("replacement token_row outside call")
                if len(set(zip(call.rows, call.slots))) != len(call.rows):
                    raise ValueError("duplicate token-row/slot replacement")
                if len(set(zip(call.rows, call.targets))) != len(call.rows):
                    raise ValueError("duplicate token-row/target-expert replacement")
                layer_requests = self._requests.setdefault(call.layer, [])
                if not layer_requests or layer_requests[-1][0] != rid:
                    layer_requests.append((rid, []))
                layer_requests[-1][1].append(call)
        for layer, layer_requests in self._requests.items():
            for rid, calls in layer_requests:
                indices = [call.call_index for call in calls]
                if indices != list(range(len(indices))):
                    raise ValueError(
                        f"layer {layer} call indices must be contiguous for request {rid}"
                    )
                if calls[0].token_window != 0:
                    raise ValueError(
                        f"layer {layer} request {rid} must start at token window 0"
                    )
            if len(layer_requests) > 1 and any(
                calls[0].num_tokens <= 1 for _, calls in layer_requests[1:]
            ):
                raise ValueError(
                    f"layer {layer} combined plan has ambiguous one-token prefill"
                )
            self._request_cursor[layer] = 0
            self._call_cursor[layer] = 0

    def apply(
        self,
        layer: int,
        router_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_requests = self._requests.get(layer)
        if layer_requests is None:
            return topk_ids, self._weights(router_logits, topk_ids, renormalize)
        request_index = self._request_cursor[layer]
        if request_index >= len(layer_requests):
            if self.passthrough_after_exhausted:
                return topk_ids, self._weights(router_logits, topk_ids, renormalize)
            raise RuntimeError(f"frozen plan exhausted at layer={layer}")

        _, calls = layer_requests[request_index]
        call_index = self._call_cursor[layer]
        observed_tokens = topk_ids.shape[0]

        if call_index >= len(calls):
            next_request = request_index + 1
            if next_request >= len(layer_requests):
                if self.passthrough_after_exhausted:
                    return topk_ids, self._weights(router_logits, topk_ids, renormalize)
                raise RuntimeError(f"frozen plan exhausted at layer={layer}")
            _, next_calls = layer_requests[next_request]
            if observed_tokens != next_calls[0].num_tokens:
                if self.passthrough_after_exhausted:
                    return topk_ids, self._weights(router_logits, topk_ids, renormalize)
                raise RuntimeError(
                    f"frozen plan identity mismatch waiting for request="
                    f"{next_calls[0].request_id} prefill layer={layer}: expected "
                    f"{next_calls[0].num_tokens} tokens, got {observed_tokens}"
                )
            request_index = next_request
            calls = next_calls
            call_index = 0
            self._request_cursor[layer] = request_index
            self._call_cursor[layer] = 0

        call = calls[call_index]
        if observed_tokens != call.num_tokens:
            # Early EOS may leave captured decode calls behind. Only an exact
            # multi-token match for the next request's prefill crosses the
            # boundary; ordinary decode never consumes a future request plan.
            next_request = request_index + 1
            if next_request < len(layer_requests):
                _, next_calls = layer_requests[next_request]
                if observed_tokens == next_calls[0].num_tokens:
                    request_index = next_request
                    calls = next_calls
                    call_index = 0
                    call = calls[0]
                    self._request_cursor[layer] = request_index
                    self._call_cursor[layer] = 0
                elif self.passthrough_after_exhausted and observed_tokens == 1:
                    return topk_ids, self._weights(router_logits, topk_ids, renormalize)
                else:
                    raise RuntimeError(
                        f"frozen plan identity mismatch request={call.request_id} "
                        f"window={call.token_window} layer={layer} call={call_index}: "
                        f"expected {call.num_tokens} tokens, got {observed_tokens}"
                    )
            elif self.passthrough_after_exhausted:
                return topk_ids, self._weights(router_logits, topk_ids, renormalize)
            else:
                raise RuntimeError(
                    f"frozen plan identity mismatch request={call.request_id} "
                    f"window={call.token_window} layer={layer} call={call_index}: "
                    f"expected {call.num_tokens} tokens, got {observed_tokens}"
                )
        self._call_cursor[layer] = call_index + 1
        if self.telemetry_path:
            self._consumed_calls[call.request_id] = self._consumed_calls.get(call.request_id, 0) + 1
            if not call.rows:
                self._passthrough_calls[call.request_id] = self._passthrough_calls.get(call.request_id, 0) + 1
            self._attempted.setdefault(call.request_id, 0)
            self._accepted.setdefault(call.request_id, [])
            self._telemetry_dirty = True
        if call.rows:
            key = (layer, request_index, call_index, topk_ids.device)
            tensors = self._device.get(key)
            if tensors is None:
                tensors = tuple(
                    torch.tensor(x, dtype=torch.long, device=topk_ids.device)
                    for x in (call.rows, call.slots, call.sources, call.targets)
                )
                self._device[key] = tensors
            rows, slots, sources, targets = tensors
            # Validation remains device-side: no .item(), CPU copy, or implicit sync.
            current = topk_ids[rows, slots].to(torch.long)
            valid = current.eq(sources)
            if self.telemetry_path:
                self._attempted[call.request_id] = (
                    self._attempted.get(call.request_id, 0) + len(call.rows)
                )
                self._accepted.setdefault(call.request_id, []).append(valid.sum())
            # A source mismatch leaves natural routing unchanged, making stale plans fail closed.
            topk_ids = topk_ids.clone()
            topk_ids[rows, slots] = torch.where(valid, targets, current).to(topk_ids.dtype)
        if (
            self.telemetry_path
            and layer == max(self._requests)
            and self._call_cursor[layer] == len(calls)
        ):
            # Profiling telemetry is materialized once, after the captured
            # prefix has completed. The CUDA hot path remains sync-free until
            # this explicit end-of-plan observation point.
            self.dump_telemetry()
        return topk_ids, self._weights(router_logits, topk_ids, renormalize)

    @staticmethod
    def _weights(router_logits, ids, renormalize):
        weights = router_logits.float().gather(1, ids.to(torch.long)).softmax(dim=1)
        if not renormalize:
            weights = router_logits.float().softmax(dim=1).gather(1, ids.to(torch.long))
        return weights.to(torch.float32)


    def dump_telemetry(self) -> None:
        if not self.telemetry_path or not self._telemetry_dirty:
            return
        accepted = {
            rid: int(torch.stack(values).sum().item()) if values else 0
            for rid, values in self._accepted.items()
        }
        requests = [
            {
                "request_id": rid,
                "attempted_replacements": attempted,
                "actual_source_matches": accepted.get(rid, 0),
                "consumed_calls": self._consumed_calls.get(rid, 0),
                "passthrough_calls": self._passthrough_calls.get(rid, 0),
            }
            for rid, attempted in self._attempted.items()
        ]
        Path(self.telemetry_path).write_text(
            json.dumps({"schema_version": 1, "plan": self.path, "requests": requests})
            + "\n"
        )
        self._telemetry_dirty = False

    def assert_consumed(self) -> None:
        remaining = {}
        for layer, layer_requests in self._requests.items():
            request_index = self._request_cursor[layer]
            call_index = self._call_cursor[layer]
            remaining[layer] = sum(
                len(calls) - (call_index if index == request_index else 0)
                for index, (_, calls) in enumerate(layer_requests)
                if index >= request_index
            )
        if any(remaining.values()):
            raise RuntimeError(f"frozen plan was not fully consumed: {remaining}")


_REPLAY: Optional[FrozenWindowPlanReplay] = None

def get_window_plan_replay() -> Optional[FrozenWindowPlanReplay]:
    global _REPLAY
    path = os.getenv("SGLANG_WINDOW_ROUTING_PLAN")
    if not path:
        return None
    resolved = str(Path(path).resolve())
    if _REPLAY is None or _REPLAY.path != resolved:
        if _REPLAY is not None:
            _REPLAY.dump_telemetry()
        _REPLAY = FrozenWindowPlanReplay(resolved)
    return _REPLAY
