import importlib.util
import json
import os
import sys
import types
import unittest
from unittest import mock
from pathlib import Path

import torch

_MODULE_PATH = (
    Path(__file__).parents[3] / "python/sglang/srt/layers/moe/balanced_routing.py"
)
for _name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.moe"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_ENERGY_PATH = _MODULE_PATH.with_name("energy_quota_shaping.py")
_ENERGY_SPEC = importlib.util.spec_from_file_location(
    "sglang.srt.layers.moe.energy_quota_shaping", _ENERGY_PATH
)
_ENERGY_MODULE = importlib.util.module_from_spec(_ENERGY_SPEC)
sys.modules[_ENERGY_SPEC.name] = _ENERGY_MODULE
_ENERGY_SPEC.loader.exec_module(_ENERGY_MODULE)
_SPEC = importlib.util.spec_from_file_location(
    "balanced_routing_under_test", _MODULE_PATH
)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
BalancedRouter = _MODULE.BalancedRouter
BalancedRoutingConfig = _MODULE.BalancedRoutingConfig


class TestBalancedRouting(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor(
            [[8.0, 7.0, 1.0, 0.0]] * 8 + [[7.0, 8.0, 1.0, 0.0]] * 8
        )
        self.natural = torch.topk(self.logits, 2, dim=-1).indices

    def test_config_serialization_and_validation(self):
        config = BalancedRoutingConfig(mode="batch-global-oracle")
        encoded = json.loads(config.to_json())
        self.assertTrue(encoded["batch_global_oracle_is_non_causal"])
        with self.assertRaises(ValueError):
            BalancedRoutingConfig(mode="unknown").validate()

    def test_affinity_invariants_determinism_and_balance(self):
        config = BalancedRoutingConfig(
            mode="affinity-constrained",
            candidate_top_c=4,
            move_budget=0.5,
            regret_weight=0.0,
            balance_weight=1.0,
            diagnostics=True,
        )
        first = BalancedRouter(config, layer_id=3)
        second = BalancedRouter(config, layer_id=3)
        weights_a, ids_a = first.reroute(
            self.logits, self.natural, renormalize=True, scoring_func="softmax"
        )
        weights_b, ids_b = second.reroute(
            self.logits, self.natural, renormalize=True, scoring_func="softmax"
        )
        torch.testing.assert_close(ids_a, ids_b)
        torch.testing.assert_close(weights_a, weights_b)
        self.assertEqual(ids_a.shape, self.natural.shape)
        self.assertTrue(torch.all(ids_a[:, 0] != ids_a[:, 1]))
        torch.testing.assert_close(weights_a.sum(dim=-1), torch.ones(16))
        natural_load = torch.bincount(self.natural.flatten(), minlength=4)
        routed_load = torch.bincount(ids_a.flatten().long(), minlength=4)
        self.assertLess(int(routed_load.max()), int(natural_load.max()))
        self.assertLessEqual(first.last_diagnostics["rerouted"], 16)

    def test_replaced_weights_use_original_softmax_scores(self):
        config = BalancedRoutingConfig(mode="round-robin")
        weights, ids = BalancedRouter(config, 0).reroute(
            self.logits[:2], self.natural[:2], renormalize=False, scoring_func="softmax"
        )
        expected = torch.softmax(self.logits[:2], dim=-1).gather(1, ids.long())
        torch.testing.assert_close(weights, expected)

    def test_static_bias_selects_on_logits_but_weights_use_original_softmax(self):
        logits = torch.tensor([[2.0, 1.0, 0.0]])
        natural = torch.topk(logits, 1, dim=-1).indices
        config = BalancedRoutingConfig(
            mode="static-bias", static_bias=(0.0, 0.75, 0.0)
        )
        weights, ids = BalancedRouter(config, 0).reroute(
            logits, natural, renormalize=False, scoring_func="softmax"
        )
        torch.testing.assert_close(ids, torch.tensor([[0]], dtype=torch.int32))
        expected = torch.softmax(logits, dim=-1).gather(1, ids.long())
        torch.testing.assert_close(weights, expected)

    def test_prefix_history_bias_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown balanced routing mode"):
            BalancedRoutingConfig(mode="prefix-history-bias").validate()

    def test_diagnostics_compare_id_sets_and_handle_zero_tokens(self):
        config = BalancedRoutingConfig(mode="round-robin", diagnostics=True)
        router = BalancedRouter(config, 0)
        logits = torch.tensor([[2.0, 1.0]])
        natural = torch.tensor([[1, 0]])
        router.reroute(logits, natural, renormalize=True, scoring_func="softmax")
        self.assertEqual(router.last_diagnostics["rerouted"], 0)
        self.assertEqual(router.last_diagnostics["regret_sum"], 0.0)

        empty_logits = torch.empty((0, 2))
        empty_ids = torch.empty((0, 1), dtype=torch.long)
        router.reroute(
            empty_logits, empty_ids, renormalize=True, scoring_func="softmax"
        )
        self.assertEqual(router.last_diagnostics["margin_mean"], 0.0)
        self.assertEqual(router.last_diagnostics["rerouted"], 0)

    def test_random_balanced_is_seeded_and_unique(self):
        config = BalancedRoutingConfig(mode="random-balanced", seed=11)
        _, ids_a = BalancedRouter(config, 1).reroute(
            self.logits, self.natural, renormalize=True, scoring_func="softmax"
        )
        _, ids_b = BalancedRouter(config, 1).reroute(
            self.logits, self.natural, renormalize=True, scoring_func="softmax"
        )
        torch.testing.assert_close(ids_a, ids_b)
        self.assertTrue(torch.all(ids_a[:, 0] != ids_a[:, 1]))
        load = torch.bincount(ids_a.flatten().long(), minlength=4)
        self.assertLessEqual(int(load.max() - load.min()), 1)

    def test_padded_rows_do_not_affect_balancing(self):
        config = BalancedRoutingConfig(
            mode="affinity-constrained",
            candidate_top_c=4,
            move_budget=1.0,
            regret_weight=0.0,
        )
        logits = torch.cat((self.logits[:4], torch.randn(3, 4)), dim=0)
        natural = torch.topk(logits, 2, dim=-1).indices
        _, ids = BalancedRouter(config, 0).reroute(
            logits,
            natural,
            renormalize=True,
            scoring_func="softmax",
            num_active_tokens=4,
        )
        torch.testing.assert_close(ids[4:], natural[4:].int())

    def _energy_config(self, **kwargs):
        values = dict(
            mode="energy-rank-shaping",
            candidate_top_c=4,
            move_budget=1.0,
            target_ep_size=2,
            target_hot_rank=1,
            target_maxmean=1.5,
            regret_threshold=1.0,
            diagnostics=True,
        )
        values.update(kwargs)
        return BalancedRoutingConfig(**values)

    def test_energy_rank_shaping_reaches_target_and_uses_softmax_weights(self):
        logits = torch.tensor([[4.0, 0.0, 3.8, -1.0]] * 4)
        natural = torch.topk(logits, 1, dim=-1).indices
        router = BalancedRouter(self._energy_config(), 0)
        weights, ids = router.reroute(
            logits, natural, renormalize=True, scoring_func="softmax"
        )
        self.assertEqual(int((ids >= 2).sum()), 3)
        self.assertEqual(router.last_diagnostics["natural_rank_loads"], [4, 0])
        self.assertEqual(router.last_diagnostics["final_rank_loads"], [1, 3])
        self.assertEqual(router.last_diagnostics["target"], 3)
        self.assertEqual(router.last_diagnostics["moves"], 3)
        self.assertEqual(len(router.last_diagnostics["regret"]), 3)
        expected = torch.softmax(logits, dim=-1).gather(1, ids.long())
        expected = expected / expected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(weights, expected)

    def test_energy_rank_shaping_obeys_budget_and_regret_threshold(self):
        logits = torch.tensor(
            [[4.0, 0.0, 3.9, -1.0], [4.0, 0.0, 3.0, -1.0]]
        )
        natural = torch.topk(logits, 1, dim=-1).indices
        budgeted = BalancedRouter(self._energy_config(move_budget=0.5), 0)
        _, ids = budgeted.reroute(
            logits, natural, renormalize=False, scoring_func="softmax"
        )
        self.assertEqual(int((ids >= 2).sum()), 1)
        self.assertEqual(budgeted.last_diagnostics["moves"], 1)
        self.assertLessEqual(
            budgeted.last_diagnostics["regret"][0],
            self._energy_config().regret_threshold,
        )

        thresholded = BalancedRouter(
            self._energy_config(move_budget=1.0, regret_threshold=0.0), 0
        )
        _, ids = thresholded.reroute(
            logits, natural, renormalize=False, scoring_func="softmax"
        )
        torch.testing.assert_close(ids, natural.int())
        self.assertEqual(thresholded.last_diagnostics["moves"], 0)

    def test_energy_rank_shaping_avoids_duplicates_and_never_moves_from_hot(self):
        logits = torch.tensor([[5.0, 1.0, 4.0, 3.0], [1.0, 0.0, 5.0, 4.0]])
        natural = torch.topk(logits, 2, dim=-1).indices
        router = BalancedRouter(
            self._energy_config(target_maxmean=1.75, regret_threshold=1.0), 0
        )
        _, ids = router.reroute(
            logits, natural, renormalize=True, scoring_func="softmax"
        )
        self.assertTrue(torch.all(ids[:, 0] != ids[:, 1]))
        natural_hot = natural >= 2
        self.assertTrue(torch.all(ids[natural_hot] == natural[natural_hot].int()))
        # Token 1 is already entirely on the hot rank and must remain unchanged.
        torch.testing.assert_close(ids[1], natural[1].int())

    def test_energy_rank_shaping_validates_ep_and_hot_rank(self):
        for config, message in (
            (self._energy_config(target_ep_size=3), "target_ep_size"),
            (self._energy_config(target_hot_rank=2), "target_hot_rank"),
            (self._energy_config(target_maxmean=1.0), "target_maxmean"),
            (self._energy_config(regret_threshold=-0.1), "regret_threshold"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    config.validate()
        with self.assertRaisesRegex(ValueError, "divisible"):
            self._energy_config(target_ep_size=4).validate(num_experts=6, top_k=1)

    def test_energy_rank_shaping_environment_and_slow_cuda_guard(self):
        env = {
            "SGLANG_BALANCED_ROUTING": "energy-rank-shaping",
            "SGLANG_BALANCED_ROUTING_TARGET_EP_SIZE": "4",
            "SGLANG_BALANCED_ROUTING_TARGET_HOT_RANK": "2",
            "SGLANG_BALANCED_ROUTING_TARGET_MAXMEAN": "1.75",
            "SGLANG_BALANCED_ROUTING_REGRET_THRESHOLD": "0.02",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = BalancedRoutingConfig.from_env()
        self.assertEqual(config.target_ep_size, 4)
        self.assertEqual(config.target_hot_rank, 2)
        self.assertEqual(config.target_maxmean, 1.75)
        self.assertEqual(config.regret_threshold, 0.02)

        if torch.cuda.is_available():
            logits = torch.tensor([[2.0, 1.0]], device="cuda")
            natural = torch.topk(logits, 1, dim=-1).indices
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "ALLOW_SLOW_DIAGNOSTIC"):
                    BalancedRouter(
                        self._energy_config(target_ep_size=2), 0
                    ).reroute(
                        logits,
                        natural,
                        renormalize=True,
                        scoring_func="softmax",
                    )

    def test_natural_config_is_disabled(self):
        config = BalancedRoutingConfig()
        self.assertFalse(config.enabled)
        self.assertEqual(config.mode, "natural")


if __name__ == "__main__":
    unittest.main()
