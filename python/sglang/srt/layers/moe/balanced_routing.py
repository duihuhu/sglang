"""Inference-only balanced MoE routing instrumentation (off by default)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.layers.moe.energy_quota_shaping import (
    EnergyQuotaPlan,
    energy_quota_shape,
)

_MODES = {
    "natural",
    "affinity-constrained",
    "static-bias",
    "random-balanced",
    "round-robin",
    "batch-global-oracle",
    "energy-rank-shaping",
    "energy-quota-shaping",
}


def _env_bool(name: str) -> bool:
    value = os.environ.get(name, "0").strip().lower()
    if value not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{name} must be boolean, got {value!r}")
    return value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BalancedRoutingConfig:
    mode: str = "natural"
    candidate_top_c: int = 8
    move_budget: float = 0.25
    regret_weight: float = 1.0
    balance_weight: float = 1.0
    seed: int = 0
    diagnostics: bool = False
    diagnostics_candidates: bool = False
    static_bias: Tuple[float, ...] = ()
    target_ep_size: int = 8
    target_hot_rank: int = 0
    target_maxmean: float = 1.5
    regret_threshold: float = 0.0

    @classmethod
    def from_env(cls):
        try:
            c = cls(
                mode=os.getenv("SGLANG_BALANCED_ROUTING", "natural")
                .strip()
                .lower()
                .replace("_", "-"),
                candidate_top_c=int(os.getenv("SGLANG_BALANCED_ROUTING_TOP_C", "8")),
                move_budget=float(
                    os.getenv("SGLANG_BALANCED_ROUTING_MOVE_BUDGET", "0.25")
                ),
                regret_weight=float(
                    os.getenv("SGLANG_BALANCED_ROUTING_REGRET_WEIGHT", "1")
                ),
                balance_weight=float(
                    os.getenv("SGLANG_BALANCED_ROUTING_BALANCE_WEIGHT", "1")
                ),
                seed=int(os.getenv("SGLANG_BALANCED_ROUTING_SEED", "0")),
                diagnostics=_env_bool("SGLANG_BALANCED_ROUTING_DIAGNOSTICS"),
                diagnostics_candidates=_env_bool(
                    "SGLANG_BALANCED_ROUTING_DIAGNOSTICS_CANDIDATES"
                ),
                static_bias=tuple(
                    float(x)
                    for x in os.getenv("SGLANG_BALANCED_ROUTING_STATIC_BIAS", "").split(
                        ","
                    )
                    if x.strip()
                ),
                target_ep_size=int(
                    os.getenv("SGLANG_BALANCED_ROUTING_TARGET_EP_SIZE", "8")
                ),
                target_hot_rank=int(
                    os.getenv("SGLANG_BALANCED_ROUTING_TARGET_HOT_RANK", "0")
                ),
                target_maxmean=float(
                    os.getenv("SGLANG_BALANCED_ROUTING_TARGET_MAXMEAN", "1.5")
                ),
                regret_threshold=float(
                    os.getenv("SGLANG_BALANCED_ROUTING_REGRET_THRESHOLD", "0")
                ),
            )
        except ValueError as e:
            raise ValueError(
                f"Invalid balanced routing environment setting: {e}"
            ) from e
        c.validate()
        return c

    @property
    def enabled(self):
        return self.mode != "natural"

    def validate(self, num_experts=None, top_k=None):
        if self.mode not in _MODES:
            raise ValueError(
                f"Unknown balanced routing mode {self.mode!r}; expected one of {sorted(_MODES)}"
            )
        if self.candidate_top_c < 1 or self.move_budget < 0:
            raise ValueError(
                "candidate_top_c must be positive and move_budget non-negative"
            )
        if self.regret_weight < 0 or self.balance_weight < 0:
            raise ValueError("regret_weight and balance_weight must be non-negative")
        if self.target_ep_size not in {2, 4, 8}:
            raise ValueError("target_ep_size must be one of 2, 4, or 8")
        if not 0 <= self.target_hot_rank < self.target_ep_size:
            raise ValueError("target_hot_rank must be in [0, target_ep_size)")
        if self.target_maxmean <= 1:
            raise ValueError("target_maxmean must be greater than 1")
        if self.regret_threshold < 0:
            raise ValueError("regret_threshold must be non-negative")
        if (
            num_experts is not None
            and top_k is not None
            and not 1 <= top_k <= num_experts
        ):
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        if (
            num_experts is not None
            and self.mode == "static-bias"
            and len(self.static_bias) != num_experts
        ):
            raise ValueError(f"static-bias requires exactly {num_experts} bias values")
        if (
            num_experts is not None
            and self.mode == "energy-rank-shaping"
            and num_experts % self.target_ep_size
        ):
            raise ValueError(
                "energy-rank-shaping requires num_experts divisible by target_ep_size"
            )

    def to_dict(self):
        d = asdict(self)
        d["static_bias"] = list(self.static_bias)
        d["batch_global_oracle_is_non_causal"] = self.mode == "batch-global-oracle"
        return d

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)


class BalancedRouter:
    def __init__(self, config, layer_id=None):
        self.config = config
        self.layer_id = layer_id
        self.last_diagnostics = None
        self.energy_quota_plan: Optional[EnergyQuotaPlan] = None
        self.energy_quota_template = self._load_energy_quota_template()
        self.last_energy_quota_target: Optional[torch.Tensor] = None

    def _load_energy_quota_template(self) -> Optional[dict[str, Any]]:
        path = os.getenv("SGLANG_ENERGY_QUOTA_PLAN")
        if self.config.mode != "energy-quota-shaping" or not path:
            return None
        payload = json.loads(Path(path).read_text())
        layers = payload.get("layers")
        if payload.get("schema_version") != "energy-quota-runtime-v1" or not isinstance(layers, list):
            raise ValueError("unsupported SGLANG_ENERGY_QUOTA_PLAN schema")
        if self.layer_id is None or not 0 <= self.layer_id < len(layers):
            raise ValueError("energy quota runtime plan does not cover this layer")
        return layers[self.layer_id]

    def _runtime_energy_quota_plan(
        self, natural_ids: torch.Tensor, num_experts: int
    ) -> EnergyQuotaPlan:
        if self.energy_quota_plan is not None:
            return self.energy_quota_plan
        template = self.energy_quota_template
        if template is None:
            raise RuntimeError(
                "energy-quota-shaping requires set_energy_quota_plan() or "
                "SGLANG_ENERGY_QUOTA_PLAN"
            )
        device = natural_ids.device
        ranks = len(template["target_rank_fraction"])
        assignments = natural_ids.numel()
        raw = torch.tensor(template["target_rank_fraction"], device=device)
        target = torch.floor(raw * assignments).to(torch.long)
        target[-1] += assignments - target.sum()
        tolerance = int(template.get("rank_tolerance", 0))
        request_ids = torch.arange(natural_ids.shape[0], device=device, dtype=torch.long)
        request_budget = torch.full(
            (natural_ids.shape[0],), int(template.get("moves_per_token", 1)),
            device=device, dtype=torch.long,
        )
        return EnergyQuotaPlan(
            expert_to_rank=torch.arange(num_experts, device=device, dtype=torch.long)
            // (num_experts // ranks),
            target_rank_loads=target,
            min_rank_loads=(target - tolerance).clamp_min(0),
            max_rank_loads=target + tolerance,
            rank_move_gain=torch.tensor(
                template["rank_move_gain"], device=device, dtype=torch.float32
            ),
            move_budget=torch.tensor(
                int(assignments * float(template["move_budget_fraction"])),
                device=device, dtype=torch.long,
            ),
            request_ids=request_ids,
            request_move_budget=request_budget,
            token_move_mask=torch.ones(
                natural_ids.shape[0], device=device, dtype=torch.bool
            ),
            regret_threshold=torch.tensor(
                template["regret_threshold"], device=device, dtype=torch.float32
            ),
            regret_weight=torch.tensor(
                template.get("regret_weight", 1.0), device=device, dtype=torch.float32
            ),
        )

    def set_energy_quota_plan(self, plan: EnergyQuotaPlan) -> None:
        """Install a fixed-shape, device-resident plan for production shaping."""
        self.energy_quota_plan = plan

    def effective_config(self):
        return {**self.config.to_dict(), "layer_id": self.layer_id}

    def reroute(
        self,
        logits,
        natural_ids,
        *,
        renormalize,
        scoring_func,
        num_active_tokens: Optional[int] = None,
    ):
        if scoring_func != "softmax":
            raise ValueError(
                "balanced routing instrumentation currently requires softmax scoring"
            )
        scores = torch.softmax(logits.float(), -1)
        total_tokens, e = scores.shape
        n = total_tokens if num_active_tokens is None else num_active_tokens
        if not 0 <= n <= total_tokens:
            raise ValueError(
                f"num_active_tokens must be in [0, {total_tokens}], got {n}"
            )
        active_logits = logits[:n].float()
        active_scores = scores[:n]
        active_natural_ids = natural_ids[:n]
        k = natural_ids.shape[1]
        self.config.validate(e, k)
        natural_ids = natural_ids.long()
        active_natural_ids = active_natural_ids.long()
        mode = self.config.mode
        if (
            mode
            in {
                "affinity-constrained",
                "batch-global-oracle",
                "energy-rank-shaping",
            }
            and logits.device.type == "cuda"
            and not _env_bool("SGLANG_BALANCED_ROUTING_ALLOW_SLOW_DIAGNOSTIC")
        ):
            raise RuntimeError(
                f"{mode} balanced routing uses host-synchronizing diagnostics and is "
                "disabled on CUDA to prevent performance contamination; set "
                "SGLANG_BALANCED_ROUTING_ALLOW_SLOW_DIAGNOSTIC=1 to opt in"
            )
        energy_diagnostics = None
        if mode == "static-bias":
            # Bias changes only expert selection. Routing weights always come from
            # the original, unbiased softmax distribution.
            ids = torch.topk(
                active_logits + active_logits.new_tensor(self.config.static_bias),
                k,
                -1,
                True,
            ).indices
        elif mode in {"round-robin", "random-balanced"}:
            flat = torch.arange(n * k, device=active_scores.device) % e
            if mode == "random-balanced":
                g = torch.Generator(device="cpu")
                g.manual_seed(self.config.seed + (self.layer_id or 0))
                flat = torch.randperm(e, generator=g).to(active_scores.device)[flat]
            else:
                flat = (flat + (self.layer_id or 0)) % e
            ids = flat.view(n, k)
        elif mode == "energy-rank-shaping":
            c = min(max(self.config.candidate_top_c, k), e)
            candidates = torch.topk(active_scores, c, -1, True).indices
            ids, energy_diagnostics = self._energy_rank_shape(
                active_scores,
                active_natural_ids,
                candidates,
                self._budget(n * k),
            )
        elif mode == "energy-quota-shaping":
            runtime_plan = self._runtime_energy_quota_plan(active_natural_ids, e)
            self.last_energy_quota_target = runtime_plan.target_rank_loads
            active_weights, ids, energy_diagnostics = energy_quota_shape(
                active_logits,
                active_natural_ids,
                runtime_plan,
                candidate_top_c=min(max(self.config.candidate_top_c, k), e),
                renormalize=renormalize,
                scores=active_scores,
            )
        else:
            c = (
                e
                if mode == "batch-global-oracle"
                else min(max(self.config.candidate_top_c, k), e)
            )
            candidates = torch.topk(active_scores, c, -1, True).indices
            budget = n * k if mode == "batch-global-oracle" else self._budget(n * k)
            ids = self._greedy(active_scores, active_natural_ids, candidates, budget)
        if mode != "energy-quota-shaping":
            active_weights = active_scores.gather(1, ids)
            active_weights = (
                active_weights / (active_weights.sum(-1, keepdim=True) + 1e-20)
                if renormalize and k
                else active_weights
            )
        if n < total_tokens:
            ids = torch.cat((ids, natural_ids[n:]), dim=0)
            natural_tail_weights = scores[n:].gather(1, natural_ids[n:])
            if renormalize and k:
                natural_tail_weights = natural_tail_weights / (
                    natural_tail_weights.sum(-1, keepdim=True) + 1e-20
                )
            weights = torch.cat((active_weights, natural_tail_weights), dim=0)
        else:
            weights = active_weights
        active_ids = ids[:n]
        load = torch.bincount(active_ids.flatten(), minlength=e)
        if self.config.diagnostics and mode != "energy-quota-shaping":
            # Compare the selected expert ID sets, not Top-K slot order. A pure
            # permutation therefore reports no reroute and no artificial regret.
            overlap = active_natural_ids.unsqueeze(2).eq(active_ids.unsqueeze(1))
            retained_per_token = overlap.any(dim=2).sum(dim=1)
            rerouted = k * n - retained_per_token.sum()
            natural_mass = active_scores.gather(1, active_natural_ids).sum(dim=1)
            selected_mass = active_scores.gather(1, active_ids).sum(dim=1)
            margin = natural_mass - selected_mass
            self.last_diagnostics = {
                "mode": mode,
                "non_causal": mode == "batch-global-oracle",
                "rerouted": int(rerouted),
                "load": load.cpu().tolist(),
                "load_max": int(load.max()) if load.numel() else 0,
                "load_min": int(load.min()) if load.numel() else 0,
                "regret_sum": float(margin.clamp_min(0).sum()),
                "margin_mean": float(margin.mean()) if n else 0.0,
            }
            if energy_diagnostics is not None:
                self.last_diagnostics.update(energy_diagnostics)
            if self.config.diagnostics_candidates:
                vals, cids = torch.topk(
                    active_scores, min(self.config.candidate_top_c, e), -1
                )
                self.last_diagnostics.update(
                    candidate_ids=cids.cpu().tolist(),
                    candidate_scores=vals.cpu().tolist(),
                )
        elif mode == "energy-quota-shaping":
            # Keep telemetry on-device; consumers may aggregate asynchronously.
            self.last_diagnostics = energy_diagnostics
        return weights.float(), ids.int()

    def _budget(self, n):
        return (
            int(math.floor(n * self.config.move_budget))
            if self.config.move_budget <= 1
            else min(int(self.config.move_budget), n)
        )

    def _greedy(self, scores, ids, candidates, budget):
        ids = ids.clone()
        n, k = ids.shape
        e = scores.shape[1]
        load = torch.bincount(ids[:n].flatten(), minlength=e).float()
        target = n * k / e
        moves = 0
        for t in range(n):
            used = set(ids[t].tolist())
            for s in range(k):
                if moves >= budget:
                    return ids
                source = int(ids[t, s])
                best = None
                for item in candidates[t]:
                    dest = int(item)
                    if dest in used:
                        continue
                    regret = float(scores[t, source] - scores[t, dest])
                    gain = float(
                        (load[source] - target) ** 2
                        + (load[dest] - target) ** 2
                        - (load[source] - 1 - target) ** 2
                        - (load[dest] + 1 - target) ** 2
                    )
                    objective = (
                        self.config.balance_weight * gain
                        - self.config.regret_weight * regret
                    )
                    key = (objective, -regret, -dest)
                    if objective > 0 and (best is None or key > best[0]):
                        best = (key, dest)
                if best:
                    dest = best[1]
                    ids[t, s] = dest
                    used.remove(source)
                    used.add(dest)
                    load[source] -= 1
                    load[dest] += 1
                    moves += 1
        return ids

    def _energy_rank_shape(self, scores, natural_ids, candidates, budget):
        """Greedily increase one EP rank's load; quality-only and synchronous."""
        ids = natural_ids.clone()
        n, k = ids.shape
        ep_size = self.config.target_ep_size
        experts_per_rank = scores.shape[1] // ep_size
        hot_rank = self.config.target_hot_rank
        hot_start = hot_rank * experts_per_rank
        hot_end = hot_start + experts_per_rank

        natural_rank_loads = torch.bincount(
            natural_ids.flatten() // experts_per_rank, minlength=ep_size
        )
        rank_loads = natural_rank_loads.clone()
        target = int(math.ceil(self.config.target_maxmean * n * k / ep_size))
        moves = []

        # Scalar conversions intentionally synchronize. This quality-only mode
        # is CUDA-guarded above and must not be used for performance results.
        choices = []
        for token in range(n):
            natural_used = set(int(x) for x in natural_ids[token].tolist())
            for slot in range(k):
                source = int(natural_ids[token, slot])
                if hot_start <= source < hot_end:
                    continue
                for candidate in candidates[token]:
                    dest = int(candidate)
                    if not hot_start <= dest < hot_end or dest in natural_used:
                        continue
                    regret = float(scores[token, source] - scores[token, dest])
                    if regret <= self.config.regret_threshold:
                        choices.append((regret, token, slot, dest, source))
        choices.sort()

        for regret, token, slot, dest, source in choices:
            if int(rank_loads[hot_rank]) >= target or len(moves) >= budget:
                break
            if int(ids[token, slot]) != source or dest in set(ids[token].tolist()):
                continue
            ids[token, slot] = dest
            rank_loads[source // experts_per_rank] -= 1
            rank_loads[hot_rank] += 1
            moves.append(regret)

        return ids, {
            "natural_rank_loads": natural_rank_loads.cpu().tolist(),
            "final_rank_loads": rank_loads.cpu().tolist(),
            "target_hot_rank": hot_rank,
            "target": target,
            "target_hot_load": target,
            "moves": len(moves),
            "regret": moves,
            "regret_sum": float(sum(moves)),
        }
