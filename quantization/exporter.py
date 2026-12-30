"""Multi-GPU resumable layer quantizer and self-contained native checkpoint exporter."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import shutil
import struct
from typing import Any

import torch

from bit_selection.plan import build_bit_plan
from core.checkpoint import CheckpointSource, load_awq_scales, load_layer_acts, sample_expert_tokens
from core.config import GPTQConfig, ModelSpec
from core.io import INDEX_FILE, digest_file, read_json, write_json, write_safetensors_verified
from core.logging import init_logger
from .awq import export_awq
from .gptq import RoutingWeightedGPTQQuantizer

logger = init_logger(__name__)

META_COPY_FILES = (
    "configuration.json",
    "tokenizer.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
)


def build_base_shard(
    source: CheckpointSource,
    shard_file: str,
    scales: dict[str, torch.Tensor] | None,
    device: str | torch.device,
    *,
    include_main_experts: bool = False,
) -> dict[str, torch.Tensor]:
    """Assemble one non-expert (and optional draft/prefix expert) safetensors shard."""
    spec = source.spec
    routed_set = set(spec.routed_layers)
    values: dict[str, torch.Tensor] = {}

    for key in source.shards[shard_file]:
        m = source.expert_regex.fullmatch(key)
        if not m:
            values[key] = source.tensor(key).contiguous()
            continue
        layer_id = int(m.group(1))
        proj = m.group(3)
        if not include_main_experts and layer_id in routed_set:
            continue
        w = source.tensor(key).to(device)
        if scales is not None:
            kind = "down" if proj == spec.proj_names["down"] else "input"
            s = scales[f"{layer_id}.{kind}"]
            w = (w.float() * s.to(device).float()).to(w.dtype)
        for suffix, tensor in export_awq(w, spec.group_size, scale_dtype=spec.scale_dtype).items():
            values[key.removesuffix("weight") + suffix] = tensor
    return values


def collect_inventory(folder: Path) -> tuple[dict[str, str], int, int]:
    from safetensors import safe_open

    mapping: dict[str, str] = {}
    total_bytes = 0
    expert_bytes = 0
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as f:
            names = list(f.keys())
        if not names or any(k in mapping for k in names):
            raise ValueError(f"Empty shard or duplicate tensor key in {file}")
        mapping.update(dict.fromkeys(names, file.name))
        with file.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            payload = file.stat().st_size - 8 - header_len
        total_bytes += payload
        if file.name.startswith("native-experts-"):
            expert_bytes += payload
    return mapping, total_bytes, expert_bytes


def write_checkpoint_metadata(source: CheckpointSource, dest: Path, scale_path: Path | None) -> None:
    spec = source.spec
    for name in META_COPY_FILES:
        src_file = source.root / name
        if src_file.is_file():
            shutil.copyfile(src_file, dest / name)

    cfg = dict(source.cfg)
    cfg["quantization_config"] = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": spec.group_size,
        "zero_point": True,
        "version": "gemm",
        "modules_to_not_convert": list(spec.modules_to_not_convert),
    }
    write_json(dest / "config.json", cfg)
    if scale_path is not None:
        shutil.copyfile(scale_path, dest / "awq_scales.pt")

    write_json(
        dest / "experiment.json",
        {
            "method": "awq_w4" if scale_path is not None else "direct_w4",
            "group_size": spec.group_size,
            "hadamard_block": spec.group_size,
            "partial": False,
            "activation_dtype": spec.scale_dtype,
            "source_index_sha256": digest_file(source.index_anchor),
            "scale_sha256": digest_file(scale_path) if scale_path is not None else None,
        },
    )


@torch.no_grad()
def _quantize_layer(
    source: CheckpointSource,
    acts_dir: Path | str,
    scales: dict[str, torch.Tensor],
    layer: int,
    layer_plan: dict[str, Any],
    device: str | torch.device,
    work_dir: Path | str,
    config: GPTQConfig,
    dest_dir: Path | str | None = None,
) -> dict[str, Any]:
    spec = source.spec
    work = Path(work_dir)
    bits = [int(b) for b in layer_plan["bits"]]
    x_all, ids, weights, _meta = load_layer_acts(acts_dir, layer, spec, device)
    inp_scale = scales[f"{layer}.input"].to(device).float()
    down_scale = scales[f"{layer}.down"].to(device).float()

    quantizer = RoutingWeightedGPTQQuantizer(spec, config)
    gen = torch.Generator(device="cpu").manual_seed(layer)
    tensors: dict[str, torch.Tensor] = {}
    fallback_rtn: list[int] = []
    roles = ("gate", "up", "down")

    for e in range(spec.num_experts):
        x_e, w_e, _ = sample_expert_tokens(x_all, ids, weights, e, config.export_max_tokens, gen)
        w_triple = source.expert_weights(
            layer, e, device, dtype=torch.float32, input_scale=inp_scale, down_scale=down_scale
        )
        parts, used_rtn = quantizer.quantize_expert(
            w_triple, x_e / inp_scale, w_e, bits[e], down_scale=down_scale
        )
        if used_rtn:
            fallback_rtn.append(e)
        for role, field_dict in zip(roles, parts):
            pfx = spec.tensor_prefix(layer, e, role)
            for k, v in field_dict.items():
                tensors[pfx + k] = v
        if e % 32 == 0 or e == spec.num_experts - 1:
            logger.info("GPTQ layer %d: expert %d/%d", layer, e + 1, spec.num_experts)

    expected_keys = spec.num_experts * 9
    if len(tensors) != expected_keys:
        raise RuntimeError(f"Expected {expected_keys} tensors at layer {layer}, got {len(tensors)}")

    out_dir = Path(dest_dir) if dest_dir is not None else (work / "native")
    shard_path = out_dir / f"native-experts-{layer:05d}.safetensors"
    file_size = write_safetensors_verified(
        shard_path,
        tensors,
        metadata={"format": config.packer, "group_size": str(spec.group_size)},
    )
    receipt = {**layer_plan, "layer": layer, "file_size": file_size, "fallback_rtn": fallback_rtn}
    write_json(work / "layers" / f"{layer}.json", receipt)
    logger.info("Exported layer %d (%d RTN fallbacks)", layer, len(fallback_rtn))
    return receipt


def _export_worker(
    rank: int,
    layers: list[int],
    bf16_dir: Path,
    spec_dict: dict[str, Any],
    acts_dir: Path,
    scale_path: Path,
    plan_layers: dict[str, dict[str, Any]],
    work_dir: Path,
    cfg_dict: dict[str, Any],
    dest_dir: Path | None = None,
) -> None:
    torch.set_num_threads(1)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    spec = ModelSpec.from_dict(spec_dict)
    cfg = GPTQConfig(**cfg_dict)
    src = CheckpointSource(bf16_dir, spec)
    scales = load_awq_scales(scale_path, spec)
    for layer in layers:
        _quantize_layer(src, acts_dir, scales, layer, plan_layers[str(layer)], device, work_dir, cfg, dest_dir=dest_dir)


class CheckpointExporter:
    """Orchestrates resumable multi-GPU expert quantization and self-contained packaging."""

    def __init__(self, spec: ModelSpec, config: GPTQConfig) -> None:
        self.spec = spec
        self.config = config

    def export(
        self,
        bf16_dir: Path,
        acts_dir: Path,
        scale_path: Path,
        plan: dict[str, Any],
        work_dir: Path,
        *,
        workers: int | None = None,
        native_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        work = Path(work_dir)
        dest = Path(native_dir) if native_dir is not None else (work / "native")
        complete_file = dest / "export_complete.json"
        if complete_file.is_file():
            return read_json(complete_file)

        todo: list[int] = []
        for layer in self.spec.routed_layers:
            done = work / "layers" / f"{layer}.json"
            shard = dest / f"native-experts-{layer:05d}.safetensors"
            if not done.is_file():
                todo.append(layer)
            elif not shard.is_file() or shard.stat().st_size != read_json(done)["file_size"]:
                raise ValueError(f"Corrupted or modified shard detected: {shard}")

        if todo:
            if workers is None:
                visible = torch.cuda.device_count() if torch.cuda.is_available() else 1
                workers = max(1, min(len(todo), visible))
            n = min(max(workers, 1), len(todo))
            cfg_dict = dict(self.config.__dict__)
            if n == 1:
                _export_worker(
                    0, todo, Path(bf16_dir), self.spec.to_dict(), Path(acts_dir),
                    Path(scale_path), plan["layers"], work, cfg_dict, dest,
                )
            else:
                with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
                    jobs = [
                        pool.submit(
                            _export_worker,
                            j,
                            todo[j::n],
                            Path(bf16_dir),
                            self.spec.to_dict(),
                            Path(acts_dir),
                            Path(scale_path),
                            plan["layers"],
                            work,
                            cfg_dict,
                            dest,
                        )
                        for j in range(n)
                    ]
                    for job in jobs:
                        job.result()

        src = CheckpointSource(bf16_dir, self.spec)
        scales = load_awq_scales(scale_path, self.spec)
        base_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        for i, shard_name in enumerate(sorted(src.shards)):
            vals = build_base_shard(src, shard_name, scales, base_device, include_main_experts=False)
            if vals:
                write_safetensors_verified(dest / f"base-{i:05d}.safetensors", vals)

        records = {str(l): read_json(work / "layers" / f"{l}.json") for l in self.spec.routed_layers}
        final_plan = build_bit_plan(
            records,
            self.spec,
            policy=str(plan.get("policy", "budget_ilp_v1")),
            method="awq_int_gptq",
            score=str(plan.get("score", "block_rel_rtn")),
            extra_metadata={k: v for k, v in plan.items() if k in ("constraints", "solver_info")},
        )

        mapping, total_bytes, expert_bytes = collect_inventory(dest)
        total_expert_params = (
            self.spec.num_experts * len(self.spec.routed_layers) * self.spec.params_per_expert
        )
        expected_expert_bytes = round(final_plan["mean_bits_per_weight"] * total_expert_params / 8.0)
        if set(mapping) != src.expected_quant_keys or expert_bytes != expected_expert_bytes:
            raise RuntimeError(
                f"Final checkpoint inventory mismatch: keys={len(mapping)}/{len(src.expected_quant_keys)}, "
                f"expert_bytes={expert_bytes}/{expected_expert_bytes}"
            )

        write_checkpoint_metadata(src, dest, Path(scale_path))
        plan_path = dest / "expert_bit_plan.json"
        write_json(plan_path, final_plan)
        write_json(dest / INDEX_FILE, {"metadata": {"total_size": total_bytes}, "weight_map": mapping})

        write_json(
            dest / "native_lowbit.json",
            {
                "format": self.config.packer,
                "model_name": self.spec.name,
                "group_size": self.spec.group_size,
                "allocator": final_plan["policy"],
                "qweight_layout": "uint8 row-major tightly packed original INT-b codes; restore left shift 4-b",
                "qzeros_layout": "uint8 row-major tightly packed original INT-b zeros; restore left shift 4-b",
                "scales": f"original {self.spec.scale_dtype} scale bits shifted by /2**(4-b)",
                "bits_by_layer": {l: r["bits"] for l, r in records.items()},
                "source_index_sha256": digest_file(src.index_anchor),
                "source_plan_sha256": digest_file(plan_path),
                "requires_runtime": self.spec.requires_runtime,
                "expert_payload_bytes": expert_bytes,
                "payload_bytes": total_bytes,
            },
        )

        summary = {
            "complete": True,
            "format": self.config.packer,
            "model_name": self.spec.name,
            "allocator": final_plan["policy"],
            "packed_layers": len(records),
            "all_integer_tensors_roundtrip_verified": True,
            "all_tensor_readbacks_verified": True,
            "expert_payload_bytes": expert_bytes,
            "tensor_bytes": total_bytes,
            "mean_bits_per_weight": final_plan["mean_bits_per_weight"],
            "counts": final_plan["expert_counts"],
            "fallback_rtn": sum(len(v["fallback_rtn"]) for v in records.values()),
        }
        write_json(complete_file, summary)
        logger.info("Native export complete: %s (%s)", dest, summary)
        return summary


def export_quantized_model(
    bf16_dir: Path | str,
    spec: ModelSpec,
    acts_dir: Path | str,
    scale_path: Path | str,
    plan: dict[str, Any],
    work_dir: Path | str,
    config: GPTQConfig,
    *,
    workers: int | None = None,
    native_dir: Path | str | None = None,
) -> dict[str, Any]:
    return CheckpointExporter(spec, config).export(
        Path(bf16_dir),
        Path(acts_dir),
        Path(scale_path),
        plan,
        Path(work_dir),
        workers=workers,
        native_dir=native_dir,
    )
