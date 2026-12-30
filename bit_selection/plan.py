"""Typed BitPlan container, validation, and JSON serialization."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import ModelSpec
from core.io import read_json, write_json


@dataclass
class BitPlan:
    """Validated per-layer expert bit-width plan with physical storage accounting."""

    data: dict[str, Any]

    @property
    def policy(self) -> str:
        return str(self.data["policy"])

    @property
    def mean_bits_per_weight(self) -> float:
        return float(self.data["mean_bits_per_weight"])

    @property
    def expert_counts(self) -> dict[str, int]:
        return dict(self.data["expert_counts"])

    def layer_bits(self, layer: int) -> list[int]:
        return [int(b) for b in self.data["layers"][str(layer)]["bits"]]

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        write_json(target, self.data)
        return target


def build_bit_plan(
    layer_records: dict[str, dict[str, Any]],
    spec: ModelSpec,
    *,
    policy: str = "budget_ilp_v1",
    method: str = "awq_int_gptq",
    score: str = "block_rel_rtn",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and strictly validate a canonical ``expert_bit_plan`` dictionary."""
    expected_layers = {str(l) for l in spec.routed_layers}
    if set(layer_records.keys()) != expected_layers:
        raise ValueError(
            f"Layer mismatch in bit plan: got {sorted(layer_records.keys())}, "
            f"expected {sorted(expected_layers)}"
        )

    costs = spec.bit_costs
    totals: Counter[int] = Counter()
    processed_layers: dict[str, Any] = {}
    for layer in spec.routed_layers:
        lkey = str(layer)
        item = layer_records[lkey]
        bits = [int(b) for b in item["bits"]]
        if len(bits) != spec.num_experts or any(b not in costs for b in bits):
            raise ValueError(
                f"Layer {layer} requires {spec.num_experts} choices in {spec.candidate_bits}"
            )
        totals.update(bits)
        counts = dict(sorted(Counter(bits).items()))
        row: dict[str, Any] = {
            "bits": bits,
            "counts": {str(k): v for k, v in counts.items()},
            "mean_bits_per_weight": sum(costs[b] for b in bits) / spec.num_experts,
        }
        for opt_key in ("layer_ref_energy", "expected_cost"):
            if opt_key in item:
                row[opt_key] = item[opt_key]
        processed_layers[lkey] = row

    total_experts = spec.num_experts * len(spec.routed_layers)
    mean_bpw = sum(costs[b] * v for b, v in totals.items()) / total_experts
    plan: dict[str, Any] = {
        "policy": policy,
        "method": method,
        "model_name": spec.name,
        "group": spec.group_size,
        "candidate_bits": list(spec.candidate_bits),
        "score": score,
        "tier_bits": {str(b): costs[b] for b in spec.candidate_bits},
        "expert_counts": {str(k): v for k, v in sorted(totals.items())},
        "mean_bits_per_weight": mean_bpw,
        "expert_permutation_applied": False,
        "layers": processed_layers,
    }
    if extra_metadata:
        plan.update(extra_metadata)
    return plan


def save_bit_plan(plan: dict[str, Any], path: Path | str) -> Path:
    return BitPlan(plan).save(path)


def load_bit_plan(path: Path | str, spec: ModelSpec) -> dict[str, Any]:
    data = read_json(path)
    if int(data.get("group", -1)) != spec.group_size:
        raise ValueError(
            f"Bit plan group_size={data.get('group')} != spec.group_size={spec.group_size}"
        )
    if data.get("expert_permutation_applied"):
        raise ValueError("Permuted expert plans are not supported")
    extra = {
        k: v
        for k, v in data.items()
        if k
        not in (
            "policy",
            "method",
            "model_name",
            "group",
            "candidate_bits",
            "score",
            "tier_bits",
            "expert_counts",
            "mean_bits_per_weight",
            "expert_permutation_applied",
            "layers",
        )
    }
    return build_bit_plan(
        data["layers"],
        spec,
        policy=str(data.get("policy", "loaded_plan")),
        method=str(data.get("method", "awq_int_gptq")),
        score=str(data.get("score", "unknown")),
        extra_metadata=extra,
    )
