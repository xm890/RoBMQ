"""Pure-PyTorch forward-hook activation & routing collector for HuggingFace MoE models."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import CalibConfig, ModelSpec
from core.logging import init_logger
from .corpus import iter_corpus_rows
from .recorder import RoutingRecorder

logger = init_logger(__name__)

DEFAULT_ROUTER_REGEX = r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)$"


def _default_router_hook(
    layer_idx: int,
    recorder: RoutingRecorder,
    top_k: int,
    norm_topk_prob: bool = True,
) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
    def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        x = inputs[0]
        if isinstance(output, torch.Tensor):
            probs = F.softmax(output.reshape(-1, output.shape[-1]).float(), dim=-1)
            topk_w, topk_ids = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        elif isinstance(output, (tuple, list)) and len(output) >= 2:
            a, b = output[0], output[1]
            if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
                return
            if a.dtype in (torch.int16, torch.int32, torch.int64):
                topk_ids, topk_w = a, b
            elif b.dtype in (torch.int16, torch.int32, torch.int64):
                topk_w, topk_ids = a, b
            else:
                probs = F.softmax(a.reshape(-1, a.shape[-1]).float(), dim=-1)
                topk_w, topk_ids = torch.topk(probs, k=top_k, dim=-1)
                if norm_topk_prob:
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            return
        recorder.record(layer_idx, x, topk_ids, topk_w)

    return hook


def find_router_modules(
    model: nn.Module,
    routed_layers: set[int],
    router_name_regex: str = DEFAULT_ROUTER_REGEX,
) -> dict[int, nn.Module]:
    """Discover per-layer router modules matching ``router_name_regex``."""
    pattern = re.compile(router_name_regex)
    found: dict[int, nn.Module] = {}
    for name, module in model.named_modules():
        m = pattern.search(name)
        if m:
            layer = int(m.group(1))
            if layer in routed_layers and layer not in found:
                found[layer] = module
    return found


@torch.no_grad()
def collect_from_module(
    model: nn.Module,
    tokenizer: Any,
    corpus_path: Path | str,
    output_dir: Path | str,
    spec: ModelSpec,
    *,
    router_name_regex: str = DEFAULT_ROUTER_REGEX,
    custom_hook_factory: Callable[[int, RoutingRecorder], Callable] | None = None,
    device: str | torch.device = "cuda:0",
    max_seq_len: int = 4096,
    dump_per_expert: int = 4096,
    max_tokens_per_layer: int = 400_000,
    chunk_tokens: int = 512,
    norm_topk_prob: bool = True,
) -> dict[int, dict[str, Any]]:
    """Run forward passes on an instantiated PyTorch MoE model and dump ``acts/``."""
    model.eval()
    recorder = RoutingRecorder(
        output_dir,
        num_experts=spec.num_experts,
        top_k=spec.top_k,
        hidden_size=spec.hidden_size,
        dump_per_expert=dump_per_expert,
        max_tokens_per_layer=max_tokens_per_layer,
        chunk_tokens=chunk_tokens,
    )
    routers = find_router_modules(model, set(spec.routed_layers), router_name_regex)
    if set(routers.keys()) != set(spec.routed_layers):
        raise ValueError(
            f"Router discovery mismatch: found {sorted(routers.keys())}, expected {spec.routed_layers}"
        )

    handles = [
        mod.register_forward_hook(
            custom_hook_factory(layer, recorder)
            if custom_hook_factory is not None
            else _default_router_hook(layer, recorder, spec.top_k, norm_topk_prob)
        )
        for layer, mod in routers.items()
    ]
    try:
        for idx, (text, _, _) in enumerate(iter_corpus_rows(corpus_path)):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            input_ids = torch.tensor([ids[:max_seq_len]], dtype=torch.long, device=device)
            model(input_ids=input_ids, use_cache=False)
            if (idx + 1) % 32 == 0:
                logger.info("Calibration collector processed %d prompts", idx + 1)
    finally:
        for handle in handles:
            handle.remove()

    return recorder.finalize(expected_layers=spec.routed_layers)


class PyTorchCollector:
    """HuggingFace AutoModelForCausalLM activation & routing collector."""

    def __init__(self, spec: ModelSpec, config: CalibConfig) -> None:
        self.spec = spec
        self.config = config

    def collect(self, bf16_dir: Path, corpus_path: Path, output_dir: Path) -> Path:
        if output_dir.exists():
            return output_dir
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading model for calibration activation capture: %s", bf16_dir)
        tok = AutoTokenizer.from_pretrained(str(bf16_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(bf16_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            local_files_only=True,
        )
        device = next(model.parameters()).device
        try:
            collect_from_module(
                model,
                tok,
                corpus_path,
                output_dir,
                self.spec,
                device=device,
                max_seq_len=self.config.max_seq_len,
                dump_per_expert=self.config.dump_per_expert,
                max_tokens_per_layer=self.config.max_tokens_per_layer,
                chunk_tokens=self.config.chunk_tokens,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return output_dir
