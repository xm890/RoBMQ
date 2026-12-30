"""Fast RTN block-output sensitivity cost estimation and multi-GPU parallel scanner."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

import torch

from core.checkpoint import (
    CheckpointSource,
    expert_hidden,
    expert_out,
    load_layer_acts,
    sample_expert_tokens,
)
from core.config import BitSelectionConfig, ModelSpec
from core.io import read_json, write_json
from core.logging import init_logger
from quantization.awq import fake_quant

logger = init_logger(__name__)


@torch.no_grad()
def _score_expert_block_rel(
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    routing_weights: torch.Tensor,
    y_ref: torch.Tensor,
    mass2_scale: float,
    spec: ModelSpec,
) -> dict[str, float]:
    """Fast group-RTN gated-block output MSE with full-stream routing energy weighting."""
    wg, wu, wd = weights
    w2 = routing_weights.square()[:, None]
    costs: dict[str, float] = {}
    for b in spec.candidate_bits:
        qg = fake_quant(wg, spec.group_size, bits=b, scale_dtype=spec.scale_dtype)
        qu = fake_quant(wu, spec.group_size, bits=b, scale_dtype=spec.scale_dtype)
        qd = fake_quant(wd, spec.group_size, bits=b, scale_dtype=spec.scale_dtype)
        y_q = expert_out(
            qg,
            qu,
            qd,
            x,
            activation=spec.activation,
            swiglu_limit=spec.swiglu_limit,
        )
        err = float((w2 * (y_q - y_ref).square()).sum().item()) * mass2_scale
        costs[str(b)] = max(0.0, err)
    return costs


@torch.no_grad()
def estimate_layer_costs(
    source: CheckpointSource,
    acts_dir: Path | str,
    layer: int,
    device: str | torch.device,
    out_dir: Path | str,
    config: BitSelectionConfig,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute (or resume cached) normalized sensitivity costs for all experts in one layer."""
    spec = source.spec
    out_path = Path(out_dir) / f"l{layer}.json"
    if out_path.is_file():
        cached = read_json(out_path)
        if (
            cached.get("layer") == layer
            and cached.get("metric") == "block_rel"
            and set(str(b) for b in spec.candidate_bits).issubset(
                set(cached["experts"]["0"]["norm_costs"].keys())
            )
        ):
            return cached

    x_all, ids, weights, meta = load_layer_acts(acts_dir, layer, spec, device)
    stream_mass2 = meta.get("mass2")
    stream_count = meta.get("count")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_rows: dict[str, dict[str, Any]] = {}
    layer_ref_energy = 0.0

    for e in range(spec.num_experts):
        x_e, w_e, mass2_scale = sample_expert_tokens(
            x_all, ids, weights, e, config.cost_max_tokens, gen, stream_mass2=stream_mass2
        )
        n_tok = int(len(x_e))
        stream_hits = float(stream_count[e]) if stream_count is not None else float(n_tok)
        if n_tok == 0:
            raw_rows[str(e)] = {
                "tokens": 0,
                "stream_hits": stream_hits,
                "mass2_scale": 0.0,
                "energy": 0.0,
                "raw_costs": {str(b): 0.0 for b in spec.candidate_bits},
            }
            continue

        w_triple = source.expert_weights(layer, e, device, dtype=torch.float32)
        h_ref = expert_hidden(
            w_triple[0],
            w_triple[1],
            x_e,
            activation=spec.activation,
            swiglu_limit=spec.swiglu_limit,
        )
        y_ref = torch.nn.functional.linear(h_ref, w_triple[2])
        energy = float((w_e.square()[:, None] * y_ref.square()).sum().item()) * mass2_scale
        if not math.isfinite(energy) or energy < 0.0:
            raise ValueError(f"Invalid reference energy at layer {layer}, expert {e}: {energy}")
        layer_ref_energy += energy

        raw_costs = _score_expert_block_rel(w_triple, x_e, w_e, y_ref, mass2_scale, spec)
        raw_rows[str(e)] = {
            "tokens": n_tok,
            "stream_hits": stream_hits,
            "mass2_scale": float(mass2_scale),
            "energy": float(energy),
            "raw_costs": raw_costs,
        }
        if e % 32 == 0 or e == spec.num_experts - 1:
            logger.info("Cost scan layer %d: expert %d/%d", layer, e + 1, spec.num_experts)

    denom = max(layer_ref_energy, 1e-30)
    experts_out: dict[str, dict[str, Any]] = {}
    for ek, row in raw_rows.items():
        local_denom = max(row["energy"], 1e-30)
        experts_out[ek] = {
            "tokens": row["tokens"],
            "stream_hits": row["stream_hits"],
            "mass2_scale": row["mass2_scale"],
            "energy": row["energy"],
            "norm_costs": {b: v / denom for b, v in row["raw_costs"].items()},
            "local_rel": {b: v / local_denom for b, v in row["raw_costs"].items()},
            "raw_costs": row["raw_costs"],
        }

    report = {
        "layer": layer,
        "metric": "block_rel",
        "group": spec.group_size,
        "candidate_bits": list(spec.candidate_bits),
        "layer_ref_energy": float(layer_ref_energy),
        "experts": experts_out,
    }
    write_json(out_path, report)
    return report


def _cost_worker(
    rank: int,
    layers: list[int],
    bf16_dir: Path,
    spec_dict: dict[str, Any],
    acts_dir: Path,
    out_dir: Path,
    cfg_dict: dict[str, Any],
) -> None:
    torch.set_num_threads(1)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    spec = ModelSpec.from_dict(spec_dict)
    cfg = BitSelectionConfig(**cfg_dict)
    src = CheckpointSource(bf16_dir, spec)
    for layer in layers:
        estimate_layer_costs(src, acts_dir, layer, device, out_dir, cfg)


def estimate_all_layer_costs(
    bf16_dir: Path | str,
    spec: ModelSpec,
    acts_dir: Path | str,
    out_dir: Path | str,
    config: BitSelectionConfig,
    *,
    workers: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Resumably compute RTN sensitivity cost tables across all routed layers."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo: list[int] = []
    for l in spec.routed_layers:
        p = out / f"l{l}.json"
        if not p.is_file():
            todo.append(l)
        else:
            cached = read_json(p)
            if not set(str(b) for b in spec.candidate_bits).issubset(
                set(cached["experts"]["0"]["norm_costs"].keys())
            ):
                todo.append(l)

    if todo:
        if workers is None:
            visible = torch.cuda.device_count() if torch.cuda.is_available() else 1
            workers = max(1, min(len(todo), visible))
        n = min(max(workers, 1), len(todo))
        cfg_dict = dict(config.__dict__)
        if n == 1:
            _cost_worker(0, todo, Path(bf16_dir), spec.to_dict(), Path(acts_dir), out, cfg_dict)
        else:
            with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
                jobs = [
                    pool.submit(
                        _cost_worker,
                        j,
                        todo[j::n],
                        Path(bf16_dir),
                        spec.to_dict(),
                        Path(acts_dir),
                        out,
                        cfg_dict,
                    )
                    for j in range(n)
                ]
                for job in jobs:
                    job.result()
    return {l: read_json(out / f"l{l}.json") for l in spec.routed_layers}
