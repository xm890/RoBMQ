"""Bit-aware multi-domain layer-shared AWQ channel scale searcher."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import random
from typing import Any

import torch

from core.checkpoint import (
    CheckpointSource,
    expert_hidden,
    load_layer_acts,
    sample_expert_tokens,
)
from core.config import AWQConfig, ModelSpec
from core.io import write_json
from core.logging import init_logger
from .awq import fake_quant

logger = init_logger(__name__)


def _stratified_sample_experts(bits_by_expert: list[int], sample_count: int, seed: int) -> list[int]:
    n_experts = len(bits_by_expert)
    if sample_count >= n_experts:
        return list(range(n_experts))
    rng = random.Random(seed)
    by_bit: dict[int, list[int]] = defaultdict(list)
    for e, b in enumerate(bits_by_expert):
        by_bit[int(b)].append(e)
    for pool in by_bit.values():
        rng.shuffle(pool)

    chosen: list[int] = []
    for b in sorted(by_bit):
        if by_bit[b] and len(chosen) < sample_count:
            chosen.append(by_bit[b].pop())
    remaining = sample_count - len(chosen)
    if remaining > 0:
        leftover: list[int] = []
        for b in sorted(by_bit):
            quota = round(remaining * len(by_bit[b]) / max(n_experts - len(chosen), 1))
            take = min(quota, len(by_bit[b]))
            chosen.extend(by_bit[b][:take])
            leftover.extend(by_bit[b][take:])
        rng.shuffle(leftover)
        if len(chosen) < sample_count:
            chosen.extend(leftover[: sample_count - len(chosen)])
        chosen = chosen[:sample_count]
    return sorted(chosen)


def _grid_search_shared_scale(
    expert_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]],
    *,
    group_size: int,
    scale_dtype: str,
    steps: int = 20,
    eval_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, dict[str, Any]]:
    act_num = None
    act_den = 0.0
    w_num = None
    w_den = 0
    targets: list[torch.Tensor] = []

    for w_mat, x_mat, w_tok, _bits, m2_scale in expert_samples:
        w_eval = w_mat.to(eval_dtype)
        x_eval = x_mat.to(eval_dtype)
        targets.append((x_eval @ w_eval.T).float())

        tok_weight = w_tok.square().float() * m2_scale
        cur_act = (x_mat.float().abs() * tok_weight[:, None]).sum(dim=0)
        act_num = cur_act if act_num is None else act_num + cur_act
        act_den += float(tok_weight.sum().item())

        cur_w = w_mat.float().abs().sum(dim=0)
        w_num = cur_w if w_num is None else w_num + cur_w
        w_den += int(w_mat.shape[0])

    amean = (act_num / max(act_den, 1e-12)).clamp_min(1e-5)
    wmean = (w_num / max(w_den, 1)).clamp_min(1e-5)

    candidates: list[tuple[str | float, torch.Tensor]] = [("identity", torch.ones_like(amean))]
    for i in range(steps + 1):
        alpha = i / steps
        s = (amean.pow(alpha) / wmean.pow(1.0 - alpha)).clamp(1e-3, 1e3)
        s = s / (s.max() * s.min()).sqrt().clamp_min(1e-12)
        candidates.append((alpha, s))

    best_loss = float("inf")
    best_scale = None
    best_alpha: str | float | None = None
    history: list[dict[str, Any]] = []

    for alpha, scale in candidates:
        total_loss = 0.0
        total_weight = 0.0
        for (w_mat, x_mat, w_tok, bits, m2_scale), target in zip(expert_samples, targets):
            w_scaled = (w_mat.float() * scale).to(eval_dtype)
            qw = fake_quant(w_scaled, group_size, bits=bits, scale_dtype=scale_dtype)
            x_scaled = (x_mat.float() / scale).to(eval_dtype)
            pred = (x_scaled @ qw.T).float()
            w2 = w_tok.square()[:, None] * m2_scale
            total_loss += float((w2 * (pred - target).square()).sum().item())
            total_weight += float(w2.sum().item()) * target.shape[1]
        mse = total_loss / max(total_weight, 1e-12)
        history.append({"alpha": alpha, "mse": mse})
        if mse < best_loss:
            best_loss = mse
            best_scale = scale.detach().cpu().float()
            best_alpha = alpha

    assert best_scale is not None
    return best_scale, {
        "best_alpha": best_alpha,
        "best_mse": best_loss,
        "identity_mse": history[0]["mse"],
        "mse_reduction_ratio": (history[0]["mse"] - best_loss) / max(history[0]["mse"], 1e-30),
        "search": history,
    }


@torch.no_grad()
def _search_single_layer(
    source: CheckpointSource,
    acts_dir: Path | str,
    layer: int,
    bits_by_expert: list[int],
    device: str | torch.device,
    out_dir: Path | str,
    config: AWQConfig,
) -> dict[str, torch.Tensor]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = out / f"layer-{layer:02d}.pt"
    receipt = out / f"layer-{layer:02d}.json"
    if saved.is_file() and receipt.is_file():
        return torch.load(saved, map_location="cpu", weights_only=True)

    spec = source.spec
    x_all, ids, weights, meta = load_layer_acts(acts_dir, layer, spec, device)
    stream_mass2 = meta.get("mass2")

    chosen = _stratified_sample_experts(bits_by_expert, config.num_experts_sample, config.seed + layer)
    tok_gen = torch.Generator(device="cpu").manual_seed(config.seed + layer * 1000)

    in_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]] = []
    down_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]] = []

    for e in chosen:
        x_e, w_e, m2_scale = sample_expert_tokens(
            x_all, ids, weights, e, config.tokens_per_expert, tok_gen, stream_mass2=stream_mass2
        )
        if len(x_e) == 0:
            continue
        wg, wu, wd = source.expert_weights(layer, e, device, dtype=torch.float32)
        h_e = expert_hidden(
            wg, wu, x_e, activation=spec.activation, swiglu_limit=spec.swiglu_limit
        )
        row_gen = torch.Generator(device="cpu").manual_seed(42000 + layer * spec.num_experts + e)
        r_in = torch.randperm(wg.shape[0], generator=row_gen)[: min(config.rows_per_proj, wg.shape[0])].to(device)
        r_dn = torch.randperm(wd.shape[0], generator=row_gen)[: min(config.rows_per_proj, wd.shape[0])].to(device)
        b = int(bits_by_expert[e])
        in_samples.append((torch.cat([wg[r_in], wu[r_in]], dim=0), x_e, w_e, b, m2_scale))
        down_samples.append((wd[r_dn], h_e, w_e, b, m2_scale))

    if not in_samples:
        raise RuntimeError(f"No active sampled experts for AWQ search at layer {layer}")

    input_scale, input_rep = _grid_search_shared_scale(
        in_samples, group_size=spec.group_size, scale_dtype=spec.scale_dtype, steps=config.grid_steps
    )
    down_scale, down_rep = _grid_search_shared_scale(
        down_samples, group_size=spec.group_size, scale_dtype=spec.scale_dtype, steps=config.grid_steps
    )

    scales = {f"{layer}.input": input_scale, f"{layer}.down": down_scale}
    tmp = saved.with_suffix(".pt.tmp")
    torch.save(scales, tmp)
    tmp.replace(saved)

    write_json(
        receipt,
        {
            "layer": layer,
            "mode": "bit_aware_multidomain_awq",
            "sampled_experts": chosen,
            "sampled_bits": [int(bits_by_expert[e]) for e in chosen],
            "rows_per_proj": config.rows_per_proj,
            "tokens_per_expert": config.tokens_per_expert,
            "input": input_rep,
            "down": down_rep,
        },
    )
    logger.info(
        "AWQ layer %d: input_alpha=%s (gain=%.1f%%), down_alpha=%s (gain=%.1f%%)",
        layer,
        input_rep["best_alpha"],
        input_rep["mse_reduction_ratio"] * 100.0,
        down_rep["best_alpha"],
        down_rep["mse_reduction_ratio"] * 100.0,
    )
    return scales


def _awq_worker(
    rank: int,
    layers: list[int],
    bf16_dir: Path,
    spec_dict: dict[str, Any],
    acts_dir: Path,
    plan_layers: dict[str, dict[str, Any]],
    out_dir: Path,
    cfg_dict: dict[str, Any],
) -> None:
    torch.set_num_threads(2)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    spec = ModelSpec.from_dict(spec_dict)
    cfg = AWQConfig(**cfg_dict)
    src = CheckpointSource(bf16_dir, spec)
    for layer in layers:
        bits = [int(b) for b in plan_layers[str(layer)]["bits"]]
        _search_single_layer(src, acts_dir, layer, bits, device, out_dir, cfg)


class BitAwareAWQSearcher:
    """Multi-GPU bit-aware layer-shared AWQ channel scale searcher."""

    def __init__(self, config: AWQConfig) -> None:
        self.config = config

    def search(
        self,
        bf16_dir: Path,
        spec: ModelSpec,
        acts_dir: Path,
        plan: dict[str, Any],
        out_dir: Path,
        *,
        workers: int | None = None,
    ) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        final_path = out / "scales.pt"
        if final_path.is_file():
            return final_path

        todo = [
            l
            for l in spec.routed_layers
            if not ((out / f"layer-{l:02d}.pt").is_file() and (out / f"layer-{l:02d}.json").is_file())
        ]
        if todo:
            if workers is None:
                visible = torch.cuda.device_count() if torch.cuda.is_available() else 1
                workers = max(1, min(len(todo), visible))
            n = min(max(workers, 1), len(todo))
            cfg_dict = {k: v for k, v in self.config.__dict__.items() if k != "preset_scales_path"}
            if n == 1:
                _awq_worker(0, todo, Path(bf16_dir), spec.to_dict(), Path(acts_dir), plan["layers"], out, cfg_dict)
            else:
                with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
                    jobs = [
                        pool.submit(
                            _awq_worker,
                            j,
                            todo[j::n],
                            Path(bf16_dir),
                            spec.to_dict(),
                            Path(acts_dir),
                            plan["layers"],
                            out,
                            cfg_dict,
                        )
                        for j in range(n)
                    ]
                    for job in jobs:
                        job.result()

        merged: dict[str, torch.Tensor] = {}
        for layer in spec.routed_layers:
            merged.update(torch.load(out / f"layer-{layer:02d}.pt", map_location="cpu", weights_only=True))
        for dl in spec.draft_layers:
            merged[f"{dl}.input"] = torch.ones(spec.hidden_size, dtype=torch.float32)
            merged[f"{dl}.down"] = torch.ones(spec.moe_intermediate_size, dtype=torch.float32)

        tmp = out / "scales.pt.tmp"
        torch.save(merged, tmp)
        tmp.replace(final_path)
        logger.info("Consolidated AWQ scales written to %s", final_path)
        return final_path


def search_all_awq_scales(
    bf16_dir: Path | str,
    spec: ModelSpec,
    acts_dir: Path | str,
    plan: dict[str, Any],
    out_dir: Path | str,
    config: AWQConfig,
    *,
    workers: int | None = None,
) -> Path:
    return BitAwareAWQSearcher(config).search(
        Path(bf16_dir), spec, Path(acts_dir), plan, Path(out_dir), workers=workers
    )
