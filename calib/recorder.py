"""Vectorized MoE routing tracker and expert-quota-balanced activation dumper."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


class RoutingRecorder:
    """Tracks full-stream expert statistics and dumps quota-balanced pre-expert activations."""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        dump_per_expert: int = 4096,
        max_tokens_per_layer: int = 400_000,
        chunk_tokens: int = 512,
        dump_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.dump_dir = Path(output_dir)
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.dump_per_expert = int(dump_per_expert)
        self.max_tokens_per_layer = int(max_tokens_per_layer)
        self.chunk_tokens = int(chunk_tokens)
        self.dump_dtype = dump_dtype

        self.stats: dict[int, dict[str, Any]] = {}
        self.expert_dumped: dict[int, torch.Tensor] = {}
        self.dumped: dict[int, int] = defaultdict(int)
        self.buffers: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = defaultdict(list)
        self.parts: dict[int, int] = defaultdict(int)

    @torch.no_grad()
    def record(
        self,
        layer: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        x = x.reshape(-1, self.hidden_size)
        topk_ids = topk_ids.reshape(-1, self.top_k)
        topk_weights = topk_weights.reshape(-1, self.top_k)
        if x.shape[0] != topk_ids.shape[0] or topk_ids.shape != topk_weights.shape:
            raise ValueError(
                f"Shape mismatch at layer {layer}: x={tuple(x.shape)}, "
                f"ids={tuple(topk_ids.shape)}, weights={tuple(topk_weights.shape)}"
            )
        entry = self.stats.get(layer)
        if entry is None:
            entry = self.stats[layer] = {
                "count": torch.zeros(self.num_experts, dtype=torch.float64, device=x.device),
                "mass": torch.zeros(self.num_experts, dtype=torch.float64, device=x.device),
                "mass2": torch.zeros(self.num_experts, dtype=torch.float64, device=x.device),
                "tokens": 0,
            }
        flat_ids = topk_ids.reshape(-1).long()
        flat_w = topk_weights.reshape(-1).double()
        entry["count"].index_add_(0, flat_ids, torch.ones_like(flat_w))
        entry["mass"].index_add_(0, flat_ids, flat_w)
        entry["mass2"].index_add_(0, flat_ids, flat_w.square())
        entry["tokens"] += int(x.shape[0])
        self._dump(layer, x, topk_ids, topk_weights)

    def _dump(
        self,
        layer: int,
        x: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        room = self.max_tokens_per_layer - self.dumped[layer]
        if room <= 0:
            return
        done = self.expert_dumped.get(layer)
        if done is None:
            done = self.expert_dumped[layer] = torch.zeros(
                self.num_experts, dtype=torch.long, device=indices.device
            )
        occ = torch.zeros(indices.shape[0], self.num_experts, dtype=torch.long, device=indices.device)
        occ.scatter_(1, indices.long(), 1)
        before = done + occ.cumsum(0) - occ
        rows = ((occ > 0) & (before < self.dump_per_expert)).any(dim=1).nonzero().squeeze(1)[:room]
        if not rows.numel():
            return
        done += occ[rows].sum(dim=0)
        self.buffers[layer].append(
            (
                x[rows].to(self.dump_dtype).cpu(),
                indices[rows].to(torch.int16).cpu(),
                weights[rows].float().cpu(),
            )
        )
        self.dumped[layer] += int(rows.numel())
        if (
            sum(b[0].shape[0] for b in self.buffers[layer]) >= self.chunk_tokens
            or self.dumped[layer] >= self.max_tokens_per_layer
        ):
            self._flush(layer)

    def _flush(self, layer: int) -> None:
        if not self.buffers[layer]:
            return
        xs, ids, ws = zip(*self.buffers[layer])
        torch.save(
            {"x": torch.cat(xs), "indices": torch.cat(ids), "weights": torch.cat(ws)},
            self.dump_dir / f"layer{layer}_part{self.parts[layer]}.pt",
        )
        self.parts[layer] += 1
        self.buffers[layer] = []

    def finalize(self, expected_layers: list[int] | None = None) -> dict[int, dict[str, Any]]:
        for layer in list(self.buffers.keys()):
            self._flush(layer)
        if expected_layers is not None and set(self.stats.keys()) != set(expected_layers):
            raise ValueError(
                f"Recorded layers {sorted(self.stats.keys())} != expected {sorted(expected_layers)}"
            )
        meta: dict[int, dict[str, Any]] = {}
        for layer, s in self.stats.items():
            meta[layer] = {
                "count": s["count"].cpu(),
                "mass": s["mass"].cpu(),
                "mass2": s["mass2"].cpu(),
                "tokens": int(s["tokens"]),
                "dumped_tokens": int(self.dumped[layer]),
                "dumped_per_expert": self.expert_dumped[layer].cpu(),
            }
        tmp = self.dump_dir / "meta.pt.tmp"
        torch.save(meta, tmp)
        tmp.replace(self.dump_dir / "meta.pt")
        return meta
