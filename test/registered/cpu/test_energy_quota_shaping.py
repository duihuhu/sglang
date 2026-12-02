import importlib.util
import sys
import unittest
from pathlib import Path

import torch

_MODULE_PATH = Path(__file__).parents[3] / "python/sglang/srt/layers/moe/energy_quota_shaping.py"
_SPEC = importlib.util.spec_from_file_location("energy_quota_shaping_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
EnergyQuotaPlan = _MODULE.EnergyQuotaPlan
energy_quota_shape = _MODULE.energy_quota_shape
energy_quota_shape_reference = _MODULE.energy_quota_shape_reference


def make_plan(device, *, n=8, e=8, ranks=2, move_budget=4, request_budget=4,
              threshold=1.0, gain=1.0):
    return EnergyQuotaPlan(
        expert_to_rank=torch.arange(e, device=device) // (e // ranks),
        target_rank_loads=torch.tensor([4, 4], device=device),
        min_rank_loads=torch.tensor([0, 0], device=device),
        max_rank_loads=torch.tensor([8, 8], device=device),
        rank_move_gain=torch.tensor([[0.0, gain], [gain, 0.0]], device=device),
        move_budget=torch.tensor(move_budget, device=device),
        request_ids=torch.arange(n, device=device) // 4,
        request_move_budget=torch.full((2,), request_budget, device=device, dtype=torch.long),
        token_move_mask=torch.ones(n, device=device, dtype=torch.bool),
        regret_threshold=torch.tensor(threshold, device=device),
        regret_weight=torch.tensor(1.0, device=device),
    )


class TestEnergyQuotaShaping(unittest.TestCase):
    def test_reaches_soft_target_and_matches_reference(self):
        # All natural assignments are rank 0; rank-1 candidate regrets increase.
        logits = torch.tensor([[5.0, 0, 0, 0, 4.9 - i * 0.01, -2, -3, -4]
                               for i in range(8)])
        natural = torch.topk(logits, 1, -1).indices
        plan = make_plan(torch.device("cpu"))
        weights, ids, diag = energy_quota_shape(
            logits, natural, plan, candidate_top_c=5, renormalize=True
        )
        ref_weights, ref_ids = energy_quota_shape_reference(
            logits, natural, plan, candidate_top_c=5, renormalize=True
        )
        torch.testing.assert_close(ids, ref_ids)
        torch.testing.assert_close(weights, ref_weights)
        torch.testing.assert_close(diag.final_rank_loads, torch.tensor([4, 4]))
        self.assertEqual(int(diag.accepted), 4)
        torch.testing.assert_close(weights.sum(-1), torch.ones(8))

    def test_invariants_budgets_threshold_and_fallback(self):
        logits = torch.tensor([
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.0, 3.9, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
            [5.0, 4.9, 0, 0, 4.8, 4.7, -1, -2],
        ])
        natural = torch.topk(logits, 2, -1).indices
        plan = make_plan(torch.device("cpu"), move_budget=2, request_budget=1, threshold=0.5)
        weights, ids, diag = energy_quota_shape(
            logits, natural, plan, candidate_top_c=6, renormalize=False
        )
        changed_slots = ids.ne(natural).sum(-1)
        self.assertTrue(bool(torch.all(changed_slots <= 1)))
        self.assertTrue(bool(torch.all(ids[:, 0] != ids[:, 1])))
        self.assertLessEqual(int(diag.accepted), 2)
        for req in range(2):
            self.assertLessEqual(int(diag.moved_mask[plan.request_ids == req].sum()), 1)
        moved_regret = (
            torch.softmax(logits, -1).gather(1, natural).sum(-1)
            - torch.softmax(logits, -1).gather(1, ids.long()).sum(-1)
        )
        self.assertTrue(bool(torch.all(moved_regret[diag.moved_mask] <= 0.5 + 1e-6)))
        expected = torch.softmax(logits, -1).gather(1, ids.long())
        torch.testing.assert_close(weights, expected)

        no_gain = make_plan(torch.device("cpu"), gain=0.0)
        _, fallback, fallback_diag = energy_quota_shape(
            logits, natural, no_gain, candidate_top_c=6, renormalize=True
        )
        torch.testing.assert_close(fallback, natural.int())
        self.assertEqual(int(fallback_diag.accepted), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_matches_cpu_reference_and_has_device_diagnostics(self):
        logits = torch.tensor([[5.0, 0, 0, 0, 4.9 - i * 0.01, -2, -3, -4]
                               for i in range(8)])
        natural = torch.topk(logits, 1, -1).indices
        cpu_plan = make_plan(torch.device("cpu"))
        ref_weights, ref_ids = energy_quota_shape_reference(
            logits, natural, cpu_plan, candidate_top_c=5, renormalize=True
        )
        cuda_plan = make_plan(torch.device("cuda"))
        weights, ids, diag = energy_quota_shape(
            logits.cuda(), natural.cuda(), cuda_plan, candidate_top_c=5, renormalize=True
        )
        torch.testing.assert_close(ids.cpu(), ref_ids)
        torch.testing.assert_close(weights.cpu(), ref_weights)
        for value in diag:
            self.assertEqual(value.device.type, "cuda")

    def test_production_source_has_no_host_sync_constructs(self):
        source = _MODULE_PATH.read_text()
        production = source.split("def energy_quota_shape_reference", 1)[0]
        for forbidden in (".item(", ".tolist(", ".cpu(", "numpy("):
            self.assertNotIn(forbidden, production)
        self.assertNotIn("for token in", production)


if __name__ == "__main__":
    unittest.main()
