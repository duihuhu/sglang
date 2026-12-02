"""CPU tests for per-layer minimal rectangular expert layouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb.expert_location import ExpertLocationMetadata


class _Model:
    @staticmethod
    def get_model_config_for_expert_location(_config):
        return SimpleNamespace(num_layers=2, num_logical_experts=4, num_groups=None)


class TestVariableExpertLocation(unittest.TestCase):
    def test_dummy_slots_are_not_dispatch_candidates(self):
        server = SimpleNamespace(device="cpu")
        model = SimpleNamespace(hf_config=object())
        mapping = [[0, 1, 0, 2, 3, -1], [0, 1, 2, 3, -1, -1]]
        with (
            patch("sglang.srt.eplb.expert_location.ModelConfigForExpertLocation.from_model_config", return_value=SimpleNamespace(num_layers=2, num_logical_experts=4, num_groups=None)),
            patch("sglang.srt.runtime_context.get_exec") as get_exec,
            patch("sglang.srt.runtime_context.get_parallel") as get_parallel,
        ):
            get_exec.return_value.moe.ep_num_redundant_experts = 0
            get_exec.return_value.moe.enable_eplb = False
            get_exec.return_value.moe.ep_dispatch_algorithm = "dynamic"
            get_exec.return_value.moe.moe_a2a_backend = "none"
            get_exec.return_value.moe.ep_join_mode = None
            get_parallel.return_value.ep_size = 2
            get_parallel.return_value.elastic_ep_initial_size = None
            metadata = ExpertLocationMetadata.init_by_mapping(
                server, model, mapping, num_physical_experts_per_layer=[6, 4]
            )
        self.assertEqual(metadata.num_physical_experts_at(0), 6)
        self.assertEqual(metadata.num_physical_experts_at(1), 4)
        self.assertEqual(metadata.num_local_physical_experts_at(0), 3)
        self.assertEqual(metadata.num_local_physical_experts_at(1), 2)
        self.assertEqual(metadata.logical_to_all_physical(0, 0), [0, 2])
        self.assertEqual(metadata.logical_to_all_physical(1, 0), [0])
        self.assertNotIn(-1, metadata.logical_to_all_physical(0, 3))
        self.assertNotIn(-1, metadata.logical_to_all_physical(1, 3))


if __name__ == "__main__":
    unittest.main()
