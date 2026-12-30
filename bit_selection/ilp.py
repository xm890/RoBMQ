"""Global physical-bit-budget constrained ILP / MCKP bit-width allocator.

Assigns a bit-width ``b_{l,e} in candidate_bits`` to every routed expert ``(l, e)``
minimizing global normalized quantization distortion under:
  1. Exact global physical bit-budget constraint (including per-group scale & zero overhead)
  2. Cold-expert minimum bit-width protection floor
  3. Optional per-layer minimum mean bit-width floor
  4. Optional per-layer Expert-Parallel (EP) shard byte-balance constraint

Uses a zero-dependency exact Multiple-Choice Knapsack lower-convex-hull solver.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.config import BitSelectionConfig, ModelSpec
from core.logging import init_logger
from .plan import build_bit_plan

logger = init_logger(__name__)


def _extract_problem_arrays(
    reports: dict[int, dict[str, Any]],
    spec: ModelSpec,
    config: BitSelectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bits = list(spec.candidate_bits)
    bit_costs = np.array([spec.bit_cost(b) for b in bits], dtype=np.float64)
    n_layers = len(spec.routed_layers)
    n_experts = spec.num_experts
    n_bits = len(bits)

    cost_table = np.zeros((n_layers, n_experts, n_bits), dtype=np.float64)
    min_b_idx = np.zeros((n_layers, n_experts), dtype=np.int64)
    cost_key = "norm_costs" if config.use_layer_normalized_cost else "raw_costs"

    cold_idx = 0
    if config.cold_min_bits is not None:
        valid = [i for i, b in enumerate(bits) if b >= config.cold_min_bits]
        if not valid:
            raise ValueError(
                f"cold_min_bits={config.cold_min_bits} exceeds all candidate_bits={bits}"
            )
        cold_idx = valid[0]

    for li, layer in enumerate(spec.routed_layers):
        rep = reports[layer]
        for e in range(n_experts):
            row = rep["experts"][str(e)]
            vals = [float(row[cost_key][str(b)]) for b in bits]
            if not np.isfinite(vals).all():
                raise ValueError(f"Non-finite sensitivity cost at layer {layer}, expert {e}: {vals}")
            cost_table[li, e, :] = vals
            if config.cold_min_bits is not None and int(row["tokens"]) < config.cold_token_threshold:
                min_b_idx[li, e] = cold_idx

    return cost_table, bit_costs, min_b_idx, np.array(bits, dtype=np.int64)


def _convex_hull_upgrades(
    costs_e: np.ndarray,
    bit_costs: np.ndarray,
    start_idx: int,
) -> list[tuple[float, int, int, float, float]]:
    n_bits = len(bit_costs)
    pts: list[int] = [start_idx]
    best_err = float(costs_e[start_idx])
    for bi in range(start_idx + 1, n_bits):
        if float(costs_e[bi]) < best_err - 1e-18:
            pts.append(bi)
            best_err = float(costs_e[bi])
    if len(pts) <= 1:
        return []

    hull: list[int] = []
    for p in pts:
        while len(hull) >= 2:
            i, j, k = hull[-2], hull[-1], p
            g1 = (costs_e[i] - costs_e[j]) / (bit_costs[j] - bit_costs[i])
            g2 = (costs_e[j] - costs_e[k]) / (bit_costs[k] - bit_costs[j])
            if g1 <= g2 + 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)

    segs: list[tuple[float, int, int, float, float]] = []
    for a, b in zip(hull[:-1], hull[1:]):
        dc = float(bit_costs[b] - bit_costs[a])
        de = float(costs_e[a] - costs_e[b])
        segs.append((de / dc, a, b, dc, de))
    return segs


class ExactMCKPSolver:
    """Zero-dependency pure-NumPy Multiple-Choice Knapsack solver."""

    def solve(
        self,
        cost_table: np.ndarray,
        bit_costs: np.ndarray,
        min_bit_index: np.ndarray,
        spec: ModelSpec,
        config: BitSelectionConfig,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n_layers, n_experts, n_bits = cost_table.shape
        total_experts = n_layers * n_experts
        chosen = min_bit_index.copy()

        budget_total = float(config.target_bits) * total_experts + 1e-9
        used_total = float(bit_costs[chosen].sum())
        if used_total > budget_total:
            raise RuntimeError(
                f"Infeasible budget: mandatory lower bounds require "
                f"{used_total / total_experts:.4f} bpw > target_bits={config.target_bits:.4f}"
            )

        # Phase 1: Optional per-layer minimum mean physical bit-width floor
        if config.layer_min_bits is not None:
            layer_target = float(config.layer_min_bits) * n_experts - 1e-9
            for li in range(n_layers):
                layer_used = float(bit_costs[chosen[li]].sum())
                if layer_used >= layer_target:
                    continue
                segs = [
                    (slope, e, a, b, dc)
                    for e in range(n_experts)
                    for slope, a, b, dc, _de in _convex_hull_upgrades(
                        cost_table[li, e], bit_costs, int(chosen[li, e])
                    )
                ]
                segs.sort(key=lambda t: t[0], reverse=True)
                for _slope, e, a, b, dc in segs:
                    if layer_used >= layer_target:
                        break
                    if chosen[li, e] == a and used_total + dc <= budget_total:
                        chosen[li, e] = b
                        layer_used += dc
                        used_total += dc
                while layer_used < layer_target:
                    best_move = None
                    for e in range(n_experts):
                        cur = int(chosen[li, e])
                        if cur + 1 < n_bits:
                            dc = float(bit_costs[cur + 1] - bit_costs[cur])
                            if used_total + dc <= budget_total:
                                gain = (cost_table[li, e, cur] - cost_table[li, e, cur + 1]) / dc
                                if best_move is None or gain > best_move[0]:
                                    best_move = (gain, e, cur + 1, dc)
                    if best_move is None:
                        raise RuntimeError(
                            f"Infeasible layer_min_bits={config.layer_min_bits} at layer "
                            f"{spec.routed_layers[li]} under target_bits={config.target_bits}"
                        )
                    _, e, nxt, dc = best_move
                    chosen[li, e] = nxt
                    layer_used += dc
                    used_total += dc

        # Phase 2: Global lower-convex-hull marginal gain allocation
        global_segs = [
            (slope, li, e, a, b, dc)
            for li in range(n_layers)
            for e in range(n_experts)
            for slope, a, b, dc, _de in _convex_hull_upgrades(
                cost_table[li, e], bit_costs, int(chosen[li, e])
            )
        ]
        global_segs.sort(key=lambda t: t[0], reverse=True)
        for _slope, li, e, a, b, dc in global_segs:
            if chosen[li, e] == a and used_total + dc <= budget_total:
                chosen[li, e] = b
                used_total += dc

        # Phase 3: Residual single-step polish for leftover budget
        while True:
            rem = budget_total - used_total
            best = None
            for li in range(n_layers):
                for e in range(n_experts):
                    cur = int(chosen[li, e])
                    for nxt in range(cur + 1, n_bits):
                        dc = float(bit_costs[nxt] - bit_costs[cur])
                        if dc <= rem:
                            de = float(cost_table[li, e, cur] - cost_table[li, e, nxt])
                            if de > 1e-18 and (best is None or de / dc > best[0]):
                                best = (de / dc, li, e, nxt, dc)
            if best is None:
                break
            _, li, e, nxt, dc = best
            chosen[li, e] = nxt
            used_total += dc

        # Phase 4: Optional EP shard balance refinement
        if config.ep_size and config.ep_size > 1 and config.ep_max_imbalance is not None:
            ep = int(config.ep_size)
            if n_experts % ep != 0:
                raise ValueError(f"num_experts ({n_experts}) must be divisible by ep_size ({ep})")
            per_shard = n_experts // ep
            for li in range(n_layers):
                for _ in range(n_experts * 2):
                    sums = [
                        float(bit_costs[chosen[li, s * per_shard : (s + 1) * per_shard]].sum())
                        for s in range(ep)
                    ]
                    hi_s, lo_s = int(np.argmax(sums)), int(np.argmin(sums))
                    if sums[hi_s] - sums[lo_s] <= config.ep_max_imbalance + 1e-9:
                        break
                    best_down = None
                    for e in range(hi_s * per_shard, (hi_s + 1) * per_shard):
                        cur = int(chosen[li, e])
                        if cur > int(min_bit_index[li, e]):
                            pen = float(cost_table[li, e, cur - 1] - cost_table[li, e, cur])
                            if best_down is None or pen < best_down[0]:
                                best_down = (pen, e)
                    best_up = None
                    for e in range(lo_s * per_shard, (lo_s + 1) * per_shard):
                        cur = int(chosen[li, e])
                        if cur + 1 < n_bits:
                            gain = float(cost_table[li, e, cur] - cost_table[li, e, cur + 1])
                            if best_up is None or gain > best_up[0]:
                                best_up = (gain, e)
                    if best_down is None or best_up is None:
                        break
                    chosen[li, best_down[1]] -= 1
                    chosen[li, best_up[1]] += 1

        obj = float(
            sum(cost_table[li, e, chosen[li, e]] for li in range(n_layers) for e in range(n_experts))
        )
        return chosen, {"backend": "exact_mckp", "objective": obj, "status": 0}


class BudgetILPAllocator:
    """Solves constrained global bit-width allocation and emits a verified ``BitPlan``."""

    def allocate(
        self,
        reports: dict[int, dict[str, Any]],
        spec: ModelSpec,
        config: BitSelectionConfig,
    ) -> dict[str, Any]:
        cost_table, bit_costs, min_b_idx, bits_arr = _extract_problem_arrays(reports, spec, config)
        chosen_idx, solve_info = ExactMCKPSolver().solve(cost_table, bit_costs, min_b_idx, spec, config)

        layer_records: dict[str, dict[str, Any]] = {}
        for li, layer in enumerate(spec.routed_layers):
            layer_bits = [int(bits_arr[idx]) for idx in chosen_idx[li]]
            layer_cost = float(sum(cost_table[li, e, chosen_idx[li, e]] for e in range(spec.num_experts)))
            layer_records[str(layer)] = {
                "bits": layer_bits,
                "layer_ref_energy": float(reports[layer]["layer_ref_energy"]),
                "expected_cost": layer_cost,
            }

        plan = build_bit_plan(
            layer_records,
            spec,
            policy="budget_ilp_v1",
            method="awq_int_gptq",
            score="block_rel_rtn",
            extra_metadata={
                "constraints": {
                    "scope": "global_ilp",
                    "target_bits": float(config.target_bits),
                    "cold_token_threshold": int(config.cold_token_threshold),
                    "cold_min_bits": config.cold_min_bits,
                    "layer_min_bits": config.layer_min_bits,
                    "ep_size": config.ep_size,
                    "ep_max_imbalance": config.ep_max_imbalance,
                    "use_layer_normalized_cost": bool(config.use_layer_normalized_cost),
                },
                "solver_info": solve_info,
            },
        )
        if plan["mean_bits_per_weight"] > config.target_bits + 1e-6:
            raise RuntimeError(
                f"Budget violation: mean_bits={plan['mean_bits_per_weight']:.6f} > target={config.target_bits:.6f}"
            )
        logger.info(
            "Solved global ILP (exact_mckp): counts=%s, mean_bpw=%.6f (target=%.4f)",
            plan["expert_counts"],
            plan["mean_bits_per_weight"],
            config.target_bits,
        )
        return plan


def solve_budget_ilp(
    reports: dict[int, dict[str, Any]],
    spec: ModelSpec,
    config: BitSelectionConfig,
) -> dict[str, Any]:
    """Functional convenience wrapper around ``BudgetILPAllocator``."""
    return BudgetILPAllocator().allocate(reports, spec, config)
