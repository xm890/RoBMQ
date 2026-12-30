"""Generic BF16 checkpoint reader, gated MoE activations, and activation shard loader."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import ModelSpec
from .io import INDEX_FILE, read_json


class CheckpointSource:
    """Lazy, handle-cached reader for sharded or single-file HF safetensors checkpoints."""

    def __init__(self, model_dir: Path | str, spec: ModelSpec) -> None:
        self.root = Path(model_dir)
        self.spec = spec
        self.cfg: dict[str, Any] = read_json(self.root / "config.json")
        self.expert_regex = spec.expert_regex()

        index_path = self.root / INDEX_FILE
        single_path = self.root / "model.safetensors"
        if index_path.is_file():
            self.weight_map: dict[str, str] = read_json(index_path)["weight_map"]
            self.index_anchor = index_path
        elif single_path.is_file():
            from safetensors import safe_open

            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
            self.index_anchor = single_path
        else:
            raise FileNotFoundError(
                f"Expected {INDEX_FILE} or model.safetensors inside {self.root}"
            )

        self.shards: dict[str, list[str]] = defaultdict(list)
        self.expected_quant_keys: set[str] = set()
        for name, shard in self.weight_map.items():
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"Unexpected shard filename in weight_map: {shard}")
            self.shards[shard].append(name)
            if self.expert_regex.fullmatch(name):
                base = name.removesuffix("weight")
                self.expected_quant_keys.update(base + s for s in ("qweight", "qzeros", "scales"))
            else:
                self.expected_quant_keys.add(name)

        for layer in spec.all_expert_layers:
            for e in range(spec.num_experts):
                for role in ("gate", "up", "down"):
                    key = spec.weight_name(layer, e, role)
                    if key not in self.weight_map:
                        raise ValueError(f"Missing source expert tensor: {key}")

        for shard in self.shards:
            if not (self.root / shard).is_file():
                raise FileNotFoundError(self.root / shard)

    @lru_cache(maxsize=128)
    def reader(self, filename: str):
        from safetensors import safe_open

        return safe_open(str(self.root / filename), framework="pt", device="cpu")

    def tensor(self, name: str) -> torch.Tensor:
        return self.reader(self.weight_map[name]).get_tensor(name)

    def expert_weights(
        self,
        layer: int,
        expert: int,
        device: str | torch.device,
        *,
        dtype: torch.dtype = torch.float32,
        input_scale: torch.Tensor | None = None,
        down_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wg = self.tensor(self.spec.weight_name(layer, expert, "gate")).to(device=device, dtype=dtype)
        wu = self.tensor(self.spec.weight_name(layer, expert, "up")).to(device=device, dtype=dtype)
        wd = self.tensor(self.spec.weight_name(layer, expert, "down")).to(device=device, dtype=dtype)
        if input_scale is not None:
            wg = wg * input_scale
            wu = wu * input_scale
        if down_scale is not None:
            wd = wd * down_scale
        return wg, wu, wd

    def check(self, allowed_dtypes: tuple[str, ...] = ("BF16", "F16", "F32")) -> None:
        for shard, names in self.shards.items():
            handle = self.reader(shard)
            if not set(names).issubset(handle.keys()):
                raise ValueError(f"Invalid weight_map entries for shard {shard}")
            for key in names:
                m = self.expert_regex.fullmatch(key)
                if m:
                    t = handle.get_slice(key)
                    expected = self.spec.expected_shape(m.group(3))
                    if t.get_dtype() not in allowed_dtypes or list(t.get_shape()) != expected:
                        raise ValueError(
                            f"Unexpected tensor layout for {key}: "
                            f"dtype={t.get_dtype()}, shape={t.get_shape()}, expected={expected}"
                        )


def expert_hidden(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    x: torch.Tensor,
    *,
    activation: str = "swiglu",
    swiglu_limit: float | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    gate = F.linear(x, w_gate)
    up = F.linear(x, w_up)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    if activation == "swiglu":
        hidden = F.silu(gate) * up
    elif activation == "geglu":
        hidden = F.gelu(gate) * up
    elif activation == "reglu":
        hidden = F.relu(gate) * up
    else:
        raise ValueError(f"Unsupported gated MoE activation: {activation}")
    return hidden / down_scale if down_scale is not None else hidden


def expert_out(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
    *,
    activation: str = "swiglu",
    swiglu_limit: float | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    h = expert_hidden(
        w_gate,
        w_up,
        x,
        activation=activation,
        swiglu_limit=swiglu_limit,
        down_scale=down_scale,
    )
    return F.linear(h, w_down)


def load_awq_scales(path: Path | str, spec: ModelSpec) -> dict[str, torch.Tensor]:
    scales = torch.load(Path(path), map_location="cpu", weights_only=True)
    for layer in spec.all_expert_layers:
        for kind, width in (("input", spec.hidden_size), ("down", spec.moe_intermediate_size)):
            key = f"{layer}.{kind}"
            if key not in scales:
                raise KeyError(f"Missing AWQ scale key: {key}")
            s = scales[key]
            if s.shape != (width,) or not bool(torch.isfinite(s).all() and (s > 0).all()):
                raise ValueError(f"Invalid AWQ scale at {key}: shape={tuple(s.shape)}")
    return scales


def load_layer_acts(
    acts_dir: Path | str,
    layer: int,
    spec: ModelSpec,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    root = Path(acts_dir)
    parts = sorted(
        root.glob(f"layer{layer}_part*.pt"),
        key=lambda p: int(p.stem.split("part")[1]),
    )
    if not parts:
        raise FileNotFoundError(f"No layer{layer}_part*.pt files found in {root}")
    data = [torch.load(p, map_location="cpu", weights_only=True) for p in parts]
    meta_all = torch.load(root / "meta.pt", map_location="cpu", weights_only=True)
    meta = meta_all[layer]
    total_rows = sum(len(part["x"]) for part in data)
    if total_rows != int(meta["dumped_tokens"]):
        raise ValueError(
            f"Token count mismatch at layer {layer}: parts={total_rows}, meta={meta['dumped_tokens']}"
        )
    x = torch.cat([d["x"] for d in data]).to(device)
    ids = torch.cat([d["indices"] for d in data]).long().to(device)
    weights = torch.cat([d["weights"] for d in data]).to(device)
    if (
        x.shape != (len(x), spec.hidden_size)
        or ids.shape != (len(x), spec.top_k)
        or weights.shape != ids.shape
        or not len(x)
        or int(ids.min()) < 0
        or int(ids.max()) >= spec.num_experts
        or not bool(torch.isfinite(weights).all())
    ):
        raise ValueError(
            f"Invalid activation layout at layer {layer}: "
            f"x={tuple(x.shape)}, ids={tuple(ids.shape)}, weights={tuple(weights.shape)}"
        )
    return x, ids, weights, meta


def sample_expert_tokens(
    x_all: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    expert_id: int,
    max_tokens: int,
    generator: torch.Generator,
    stream_mass2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Sample routed tokens for one expert and compute unbiased full-stream mass2 scale."""
    hit = indices == expert_id
    rows = hit.any(dim=1).nonzero().squeeze(1)
    if rows.numel() == 0:
        return x_all[:0].float(), weights[:0, 0].float(), 0.0
    w_all = (weights * hit)[rows].sum(dim=1).float()
    if rows.numel() > max_tokens:
        pick = torch.randperm(rows.numel(), generator=generator)[:max_tokens].to(rows.device)
        rows = rows[pick]
        w = w_all[pick]
    else:
        w = w_all
    used = float(w.double().square().sum())
    target = float(stream_mass2[expert_id]) if stream_mass2 is not None else float(w_all.double().square().sum())
    return x_all[rows].float(), w, (target / used if used > 0.0 else 0.0)
