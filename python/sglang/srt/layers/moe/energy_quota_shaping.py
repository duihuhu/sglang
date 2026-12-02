"""GPU-resident Top-C minimum-regret shaping for energy-aware MoE routing.

The production function in this module is deliberately composed only of tensor
operations.  Its fixed-shape inputs are suitable for CUDA graph capture and
``torch.compile``; it never reads device data in Python.  The CPU reference at
the bottom is test-only and intentionally favors clarity over speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class EnergyQuotaPlan:
    """Planner-to-router contract. All fields must reside beside router logits.

    ``target_rank_loads`` is the desired soft load vector. ``min/max_rank_loads``
    bound the reachable envelope. ``rank_move_gain[src, dst]`` is the predicted
    energy benefit of one assignment move. Budgets are integer tensors; request
    ids index ``request_move_budget``. A false token mask disables shaping.
    """

    expert_to_rank: torch.Tensor       # [E], int64
    target_rank_loads: torch.Tensor    # [R], int64
    min_rank_loads: torch.Tensor       # [R], int64
    max_rank_loads: torch.Tensor       # [R], int64
    rank_move_gain: torch.Tensor       # [R, R], float
    move_budget: torch.Tensor          # scalar, int64
    request_ids: torch.Tensor          # [N], int64
    request_move_budget: torch.Tensor  # [Q], int64
    token_move_mask: torch.Tensor      # [N], bool
    regret_threshold: torch.Tensor     # scalar, float
    regret_weight: torch.Tensor        # scalar, float


class EnergyShapingDiagnostics(NamedTuple):
    natural_rank_loads: torch.Tensor
    final_rank_loads: torch.Tensor
    proposed: torch.Tensor
    accepted: torch.Tensor
    regret_sum: torch.Tensor
    move_src_rank: torch.Tensor
    move_dst_rank: torch.Tensor
    moved_mask: torch.Tensor


def _validate_static_shapes(
    logits: torch.Tensor,
    natural_ids: torch.Tensor,
    plan: EnergyQuotaPlan,
    candidate_top_c: int,
) -> None:
    """Validate metadata only; never inspect tensor values."""
    if logits.ndim != 2 or natural_ids.ndim != 2:
        raise ValueError("logits and natural_ids must be rank-2 tensors")
    n, e = logits.shape
    if natural_ids.shape[0] != n:
        raise ValueError("natural_ids token dimension must match logits")
    if not natural_ids.shape[1] <= candidate_top_c <= e:
        raise ValueError("candidate_top_c must be in [top_k, num_experts]")
    if plan.expert_to_rank.shape != (e,):
        raise ValueError("expert_to_rank must have shape [num_experts]")
    r = plan.target_rank_loads.numel()
    if r == 0 or plan.rank_move_gain.shape != (r, r):
        raise ValueError("rank_move_gain must have shape [num_ranks, num_ranks]")
    if plan.min_rank_loads.shape != (r,) or plan.max_rank_loads.shape != (r,):
        raise ValueError("rank envelope tensors must have shape [num_ranks]")
    if plan.request_ids.shape != (n,) or plan.token_move_mask.shape != (n,):
        raise ValueError("request_ids and token_move_mask must have shape [tokens]")
    tensors = (
        plan.expert_to_rank,
        plan.target_rank_loads,
        plan.min_rank_loads,
        plan.max_rank_loads,
        plan.rank_move_gain,
        plan.move_budget,
        plan.request_ids,
        plan.request_move_budget,
        plan.token_move_mask,
        plan.regret_threshold,
        plan.regret_weight,
    )
    if any(t.device != logits.device for t in tensors):
        raise ValueError("all plan tensors must be on the logits device")


def energy_quota_shape(
    logits: torch.Tensor,
    natural_ids: torch.Tensor,
    plan: EnergyQuotaPlan,
    *,
    candidate_top_c: int,
    renormalize: bool,
    scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, EnergyShapingDiagnostics]:
    """Shape natural Top-K toward a planner envelope on a tensor-only hot path.

    Each token emits at most one proposal: its minimum-regret valid replacement
    among natural slots and Top-C experts. Proposals are globally regret-sorted,
    then admitted by total, source, destination, and per-request prefix budgets.
    Prefix admission is conservative when several constraints interact, which is
    intentional for a soft quota: it can underfill but can never violate a bound.
    """
    _validate_static_shapes(logits, natural_ids, plan, candidate_top_c)
    natural_ids = natural_ids.to(torch.long)
    n, e = logits.shape
    k = natural_ids.shape[1]
    r = plan.target_rank_loads.numel()

    scores = torch.softmax(logits.float(), dim=-1) if scores is None else scores
    candidate_scores, candidates = torch.topk(
        scores, candidate_top_c, dim=-1, largest=True, sorted=True
    )
    natural_scores = scores.gather(1, natural_ids)
    natural_ranks = plan.expert_to_rank[natural_ids]
    candidate_ranks = plan.expert_to_rank[candidates]
    natural_loads = torch.bincount(natural_ranks.reshape(-1), minlength=r)

    # [N,K,C] candidate replacement lattice. Duplicate checks use the original
    # Top-K set; only one accepted replacement per token makes that sufficient.
    src_rank = natural_ranks[:, :, None]
    dst_rank = candidate_ranks[:, None, :]
    regret = natural_scores[:, :, None] - candidate_scores[:, None, :]
    duplicate = candidates[:, None, :, None].eq(natural_ids[:, None, None, :]).any(-1)
    surplus = natural_loads - torch.maximum(plan.target_rank_loads, plan.min_rank_loads)
    deficit = torch.minimum(plan.target_rank_loads, plan.max_rank_loads) - natural_loads
    gain = plan.rank_move_gain[src_rank, dst_rank]
    utility = gain - plan.regret_weight * regret
    valid = (
        (src_rank != dst_rank)
        & (surplus[src_rank] > 0)
        & (deficit[dst_rank] > 0)
        & (~duplicate)
        & (regret >= 0)
        & (regret <= plan.regret_threshold)
        & (utility > 0)
        & plan.token_move_mask[:, None, None]
    )

    flat_regret = torch.where(valid, regret, torch.full_like(regret, torch.inf)).flatten(1)
    best_flat = flat_regret.argmin(dim=1)
    best_regret = flat_regret.gather(1, best_flat[:, None]).squeeze(1)
    proposal = torch.isfinite(best_regret)
    best_slot = torch.div(best_flat, candidate_top_c, rounding_mode="floor")
    best_candidate_col = best_flat.remainder(candidate_top_c)
    token_idx = torch.arange(n, device=logits.device)
    best_dest = candidates[token_idx, best_candidate_col]
    best_src_rank = natural_ranks[token_idx, best_slot]
    best_dst_rank = plan.expert_to_rank[best_dest]

    # Sort fixed N proposals; invalid entries sort last. Stable token order breaks
    # equal-regret ties deterministically without any host-visible scalar.
    order = torch.argsort(best_regret, stable=True)
    sorted_valid = proposal[order]
    sorted_src = best_src_rank[order]
    sorted_dst = best_dst_rank[order]
    sorted_req = plan.request_ids[order]
    positions = torch.arange(n, device=logits.device)

    src_prefix = torch.cumsum(
        torch.nn.functional.one_hot(sorted_src, num_classes=r).to(torch.int64)
        * sorted_valid[:, None],
        dim=0,
    ).gather(1, sorted_src[:, None]).squeeze(1)
    dst_prefix = torch.cumsum(
        torch.nn.functional.one_hot(sorted_dst, num_classes=r).to(torch.int64)
        * sorted_valid[:, None],
        dim=0,
    ).gather(1, sorted_dst[:, None]).squeeze(1)
    # Per-request ordinal in proposal order using O(N) storage. Sorting the
    # composite (request, proposal-position) key groups requests while retaining
    # regret order; invalid proposals are assigned a sentinel group.
    q = plan.request_move_budget.numel()
    req_key = torch.where(sorted_valid, sorted_req, torch.full_like(sorted_req, q))
    req_group_order = torch.argsort(req_key * (n + 1) + positions, stable=True)
    grouped_req = req_key[req_group_order]
    group_start = torch.cat(
        (
            torch.ones(1, dtype=torch.bool, device=logits.device),
            grouped_req[1:] != grouped_req[:-1],
        )
    )
    start_positions = torch.where(group_start, positions, torch.zeros_like(positions))
    segment_start = torch.cummax(start_positions, dim=0).values
    grouped_ordinal = positions - segment_start + 1
    req_prefix = torch.empty_like(grouped_ordinal).scatter(
        0, req_group_order, grouped_ordinal
    )
    accepted_sorted = (
        sorted_valid
        & (positions < plan.move_budget)
        & (src_prefix <= surplus[sorted_src].clamp_min(0))
        & (dst_prefix <= deficit[sorted_dst].clamp_min(0))
        & (req_prefix <= plan.request_move_budget[sorted_req])
    )
    moved = torch.zeros(n, dtype=torch.bool, device=logits.device).scatter(
        0, order, accepted_sorted
    )

    ids = natural_ids.clone()
    old_at_slot = ids[token_idx, best_slot]
    ids[token_idx, best_slot] = torch.where(moved, best_dest, old_at_slot)
    weights = scores.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)

    final_ranks = plan.expert_to_rank[ids]
    final_loads = torch.bincount(final_ranks.reshape(-1), minlength=r)
    diagnostics = EnergyShapingDiagnostics(
        natural_rank_loads=natural_loads,
        final_rank_loads=final_loads,
        proposed=proposal.sum(),
        accepted=moved.sum(),
        regret_sum=torch.where(moved, best_regret, 0).sum(),
        move_src_rank=torch.where(moved, best_src_rank, -1),
        move_dst_rank=torch.where(moved, best_dst_rank, -1),
        moved_mask=moved,
    )
    return weights.float(), ids.int(), diagnostics


def energy_quota_shape_reference(
    logits: torch.Tensor,
    natural_ids: torch.Tensor,
    plan: EnergyQuotaPlan,
    *,
    candidate_top_c: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential CPU semantic reference implementing exact greedy admission."""
    if logits.device.type != "cpu":
        raise ValueError("reference implementation is CPU-only")
    scores = torch.softmax(logits.float(), -1)
    candidates = torch.topk(scores, candidate_top_c, -1, True, True).indices
    ids = natural_ids.long().clone()
    r = plan.target_rank_loads.numel()
    ranks = plan.expert_to_rank
    loads = torch.bincount(ranks[ids].flatten(), minlength=r)
    target = torch.minimum(plan.target_rank_loads, plan.max_rank_loads)
    floor = torch.maximum(plan.target_rank_loads, plan.min_rank_loads)
    proposals = []
    for token in range(ids.shape[0]):
        if not bool(plan.token_move_mask[token]):
            continue
        used = set(ids[token].tolist())
        best = None
        for slot in range(ids.shape[1]):
            source = int(ids[token, slot])
            sr = int(ranks[source])
            if int(loads[sr]) <= int(floor[sr]):
                continue
            for dest_t in candidates[token]:
                dest = int(dest_t)
                dr = int(ranks[dest])
                regret = float(scores[token, source] - scores[token, dest])
                utility = float(plan.rank_move_gain[sr, dr] - plan.regret_weight * regret)
                key = (regret, token, slot, dest)
                if (
                    sr != dr
                    and dest not in used
                    and int(loads[dr]) < int(target[dr])
                    and 0 <= regret <= float(plan.regret_threshold)
                    and utility > 0
                    and (best is None or key < best[0])
                ):
                    best = (key, slot, dest, sr, dr)
        if best is not None:
            proposals.append((best[0], token, *best[1:]))
    proposals.sort()
    request_used = torch.zeros_like(plan.request_move_budget)
    moves = 0
    for _, token, slot, dest, sr, dr in proposals:
        req = int(plan.request_ids[token])
        if moves >= int(plan.move_budget):
            break
        if request_used[req] >= plan.request_move_budget[req]:
            continue
        if loads[sr] <= floor[sr] or loads[dr] >= target[dr]:
            continue
        ids[token, slot] = dest
        loads[sr] -= 1
        loads[dr] += 1
        request_used[req] += 1
        moves += 1
    weights = scores.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
    return weights.float(), ids.int()
