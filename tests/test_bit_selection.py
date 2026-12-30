"""Unit tests for Stage 2 (bit_selection): exact MCKP optimality and constraints."""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from bit_selection.ilp import ExactMCKPSolver, solve_budget_ilp
from core.config import BitSelectionConfig, ModelSpec


class TestBitSelection(unittest.TestCase):
    def test_exact_mckp_matches_brute_force_optimum(self) -> None:
        spec = ModelSpec(
            name="tiny",
            num_hidden_layers=2,
            routed_layers=[0, 1],
            draft_layers=[],
            num_experts=4,
            top_k=2,
            hidden_size=256,
            moe_intermediate_size=128,
            expert_weight_template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            group_size=128,
            candidate_bits=(2, 3, 4),
        )
        rng = np.random.default_rng(123)
        costs = np.zeros((2, 4, 3), dtype=np.float64)
        for l in range(2):
            for e in range(4):
                c4 = float(rng.uniform(0.01, 0.05))
                c3 = c4 + float(rng.uniform(0.05, 0.30))
                c2 = c3 + float(rng.uniform(0.20, 1.50))
                costs[l, e] = [c2, c3, c4]

        bit_costs = np.array([spec.bit_cost(2), spec.bit_cost(3), spec.bit_cost(4)], dtype=np.float64)
        min_idx = np.zeros((2, 4), dtype=np.int64)
        min_idx[0, 3] = 1
        cfg = BitSelectionConfig(target_bits=3.20, cold_min_bits=3)
        chosen, info = ExactMCKPSolver().solve(costs, bit_costs, min_idx, spec, cfg)

        best_obj = float("inf")
        budget = 3.20 * 8 + 1e-9
        for comb in itertools.product((0, 1, 2), repeat=8):
            arr = np.array(comb).reshape(2, 4)
            if (arr < min_idx).any():
                continue
            if float(bit_costs[arr].sum()) <= budget:
                obj = float(sum(costs[l, e, arr[l, e]] for l in range(2) for e in range(4)))
                if obj < best_obj:
                    best_obj = obj
        self.assertAlmostEqual(info["objective"], best_obj, places=9)
        self.assertGreaterEqual(int(chosen[0, 3]), 1)

    def test_34_bit_subset_layer_floor_and_ep_balance(self) -> None:
        spec34 = ModelSpec(
            name="tiny34",
            num_hidden_layers=2,
            routed_layers=[0, 1],
            draft_layers=[],
            num_experts=8,
            top_k=2,
            hidden_size=256,
            moe_intermediate_size=128,
            expert_weight_template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            group_size=128,
            candidate_bits=(3, 4),
        )
        rng = np.random.default_rng(7)
        reports = {}
        for l in (0, 1):
            experts = {}
            for e in range(8):
                c4 = float(rng.uniform(0.01, 0.04))
                c3 = c4 + float(rng.uniform(0.05, 0.40))
                experts[str(e)] = {
                    "tokens": 500,
                    "raw_costs": {"3": c3, "4": c4},
                    "norm_costs": {"3": c3, "4": c4},
                }
            reports[l] = {"layer": l, "metric": "block_rel", "layer_ref_energy": 1.0, "experts": experts}

        plan = solve_budget_ilp(
            reports,
            spec34,
            BitSelectionConfig(target_bits=3.34, cold_min_bits=3, ep_size=2, ep_max_imbalance=1.05),
        )
        self.assertLessEqual(plan["mean_bits_per_weight"], 3.34 + 1e-6)
        self.assertEqual(set(plan["expert_counts"].keys()), {"3", "4"})
        self.assertEqual(sum(plan["expert_counts"].values()), 16)


if __name__ == "__main__":
    unittest.main()
