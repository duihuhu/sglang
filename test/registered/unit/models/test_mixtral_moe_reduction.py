"""Mixtral must combine partial MoE outputs across both parallel axes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import mixtral


class TestMixtralMoEReduction(unittest.TestCase):
    def run_forward(self, ep_size, tp_size, skip=False):
        layer = SimpleNamespace(
            ep_size=ep_size,
            tp_size=tp_size,
            hidden_size=4,
            layer_id=0,
            gate=Mock(return_value=(torch.zeros(2, 8), None)),
            topk=Mock(return_value=object()),
            experts=Mock(return_value=torch.ones(2, 4)),
        )
        with (
            patch.object(mixtral.ExpertLocationDispatchInfo, "init_new", return_value=None),
            patch.object(mixtral, "should_skip_post_experts_all_reduce", return_value=skip),
            patch.object(mixtral, "moe_expert_parallel_all_reduce", side_effect=lambda x: x * ep_size) as ep,
            patch.object(mixtral, "moe_tensor_model_parallel_all_reduce", side_effect=lambda x: x * tp_size) as tp,
        ):
            output = mixtral.MixtralMoE.forward(layer, torch.zeros(2, 4))
        return output, ep.call_count, tp.call_count

    def test_ep_only_combines_all_expert_ranks(self):
        output, ep_calls, tp_calls = self.run_forward(ep_size=4, tp_size=1)
        torch.testing.assert_close(output, torch.full((2, 4), 4.0))
        self.assertEqual((ep_calls, tp_calls), (1, 0))

    def test_combines_both_parallel_axes(self):
        output, ep_calls, tp_calls = self.run_forward(ep_size=2, tp_size=2)
        torch.testing.assert_close(output, torch.full((2, 4), 4.0))
        self.assertEqual((ep_calls, tp_calls), (1, 1))

    def test_backend_combination_is_not_reduced_again(self):
        output, ep_calls, tp_calls = self.run_forward(ep_size=4, tp_size=1, skip=True)
        torch.testing.assert_close(output, torch.ones(2, 4))
        self.assertEqual((ep_calls, tp_calls), (0, 0))

    def test_tp_only_combines_tensor_shards(self):
        output, ep_calls, tp_calls = self.run_forward(ep_size=1, tp_size=4)
        torch.testing.assert_close(output, torch.full((2, 4), 4.0))
        self.assertEqual((ep_calls, tp_calls), (0, 1))


if __name__ == "__main__":
    unittest.main()
