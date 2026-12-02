"""Post-window GPU aggregation for production energy-quota routing telemetry."""
from __future__ import annotations
import json, os, re, threading, time
from pathlib import Path

import torch


class EnergyQuotaTelemetryHook:
    _LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

    def __init__(self, config):
        self.output = Path(config["output"])
        self.dump_request = Path(config["dump_request"])
        self.num_layers = int(config.get("num_layers", 48))
        self.layers = {}
        self.accumulators = {}
        self.dump_requested = False
        self.dumped = False
        self.output.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._watch, daemon=True).start()

    def register_module(self, name, module):
        match = self._LAYER_RE.search(name)
        if match is None:
            raise ValueError(f"cannot extract layer from {name!r}")
        layer = int(match.group(1))
        if layer in self.layers and self.layers[layer] is not module:
            raise ValueError(f"duplicate energy telemetry layer {layer}")
        self.layers[layer] = module
        module._energy_telemetry_layer = layer

    def _watch(self):
        while not self.dumped:
            if self.dump_request.exists():
                self.dump_requested = True
                return
            time.sleep(0.02)

    def _dump(self, device):
        torch.cuda.synchronize(device)
        rows = []
        for layer in sorted(self.accumulators):
            a = self.accumulators[layer]
            natural = a["natural_rank_loads"].cpu().tolist()
            final = a["final_rank_loads"].cpu().tolist()
            target = a["target_rank_loads"].cpu().tolist()
            rows.append({"layer": layer, "calls": a["calls"],
                         "natural_rank_loads": natural, "final_rank_loads": final,
                         "target_rank_loads": target,
                         "proposed": int(a["proposed"].cpu()),
                         "accepted": int(a["accepted"].cpu()),
                         "regret_sum": float(a["regret_sum"].cpu()),
                         "assignments": int(sum(natural))})
        path = self.output / f"telemetry-{os.getpid()}.json"
        path.write_text(json.dumps({"schema_version":"energy-quota-telemetry-v1",
                                    "pid":os.getpid(), "layers":rows}, indent=2)+"\n")
        self.dumped = True

    def __call__(self, module, _inputs, output):
        layer = module._energy_telemetry_layer
        diag = module.get_balanced_routing_diagnostics()
        target = module.balanced_router.last_energy_quota_target
        if self.dump_requested and not self.dumped and layer == 0:
            device = diag.accepted.device if diag is not None else target.device
            self._dump(device)
        if diag is None or target is None:
            return
        if layer not in self.accumulators:
            self.accumulators[layer] = {
                "calls": 0,
                "natural_rank_loads": torch.zeros_like(diag.natural_rank_loads),
                "final_rank_loads": torch.zeros_like(diag.final_rank_loads),
                "target_rank_loads": torch.zeros_like(target),
                "proposed": torch.zeros_like(diag.proposed),
                "accepted": torch.zeros_like(diag.accepted),
                "regret_sum": torch.zeros_like(diag.regret_sum),
            }
        a = self.accumulators[layer]
        a["calls"] += 1
        for key in ("natural_rank_loads", "final_rank_loads", "proposed", "accepted", "regret_sum"):
            a[key].add_(getattr(diag, key))
        a["target_rank_loads"].add_(target)


_HOOK = None
def create_energy_quota_telemetry_hook(config):
    global _HOOK
    if _HOOK is None:
        _HOOK = EnergyQuotaTelemetryHook(config)
    return _HOOK
