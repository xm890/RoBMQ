"""Exhaustive positive and negative tests for zero-copy model compatibility gating."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from core.compatibility import check_compatibility
from core.exceptions import ConfigValidationError, UnsupportedModelError
from pipeline import MoEQuantizer, QuantConfig
from core.io import INDEX_FILE, write_json


def _write_sharded_checkpoint(root: Path, cfg: dict, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_name))
    write_json(
        root / INDEX_FILE,
        {"metadata": {"total_size": 0}, "weight_map": {k: shard_name for k in tensors}},
    )
    return root


def _make_moe_tensors(
    *,
    template: str,
    projs: dict[str, str],
    layers: list[int],
    num_experts: int,
    hidden: int,
    inter: int,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((32, hidden), dtype=dtype),
        "lm_head.weight": torch.zeros((32, hidden), dtype=dtype),
    }
    for l in layers:
        for e in range(num_experts):
            tensors[template.format(layer=l, expert=e, proj=projs["gate"])] = torch.zeros((inter, hidden), dtype=dtype)
            tensors[template.format(layer=l, expert=e, proj=projs["up"])] = torch.zeros((inter, hidden), dtype=dtype)
            tensors[template.format(layer=l, expert=e, proj=projs["down"])] = torch.zeros((hidden, inter), dtype=dtype)
    return tensors


class TestCompatibility(unittest.TestCase):
    def test_supported_standard_swiglu_mixtral_vlm_and_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1) Standard SwiGLU MoE (GLM / DeepSeek / Qwen-MoE layout)
            t_std = _make_moe_tensors(
                template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[1, 2],
                num_experts=4,
                hidden=256,
                inter=128,
            )
            p_std = _write_sharded_checkpoint(
                base / "std_moe",
                {
                    "model_type": "deepseek_v3",
                    "architectures": ["DeepseekV3ForCausalLM"],
                    "num_hidden_layers": 3,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "n_routed_experts": 4,
                    "num_experts_per_tok": 2,
                    "hidden_act": "silu",
                },
                t_std,
            )
            r_std = check_compatibility(p_std)
            self.assertTrue(r_std.compatible, r_std.summary())
            self.assertEqual(r_std.arch_family, "standard_swiglu_moe")
            self.assertEqual(r_std.model_spec.routed_layers, [1, 2])
            self.assertEqual(r_std.supported_group_sizes, [16])

            # 2) Mixtral MoE (w1/w3/w2)
            t_mix = _make_moe_tensors(
                template="model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}.weight",
                projs={"gate": "w1", "up": "w3", "down": "w2"},
                layers=[0, 1],
                num_experts=4,
                hidden=256,
                inter=128,
                dtype=torch.float16,
            )
            p_mix = _write_sharded_checkpoint(
                base / "mixtral_moe",
                {
                    "model_type": "mixtral",
                    "architectures": ["MixtralForCausalLM"],
                    "num_hidden_layers": 2,
                    "hidden_size": 256,
                    "intermediate_size": 128,
                    "num_local_experts": 4,
                    "num_experts_per_tok": 2,
                    "hidden_act": "silu",
                },
                t_mix,
            )
            r_mix = check_compatibility(p_mix)
            self.assertTrue(r_mix.compatible, r_mix.summary())
            self.assertEqual(r_mix.arch_family, "mixtral_moe")
            self.assertEqual(r_mix.dtype, "F16")
            self.assertEqual(r_mix.model_spec.proj_names, {"gate": "w1", "up": "w3", "down": "w2"})

            # 3) VLM text-backbone MoE + single-file model.safetensors
            t_vlm = _make_moe_tensors(
                template="model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[0],
                num_experts=4,
                hidden=256,
                inter=128,
            )
            p_vlm = base / "vlm_moe"
            p_vlm.mkdir()
            write_json(
                p_vlm / "config.json",
                {
                    "model_type": "multimodal_moe",
                    "text_config": {
                        "model_type": "qwen3_moe",
                        "num_hidden_layers": 1,
                        "hidden_size": 256,
                        "moe_intermediate_size": 128,
                        "num_experts": 4,
                        "num_experts_per_tok": 2,
                        "hidden_act": "gelu",
                    },
                },
            )
            save_file(t_vlm, str(p_vlm / "model.safetensors"))
            r_vlm = check_compatibility(p_vlm)
            self.assertTrue(r_vlm.compatible, r_vlm.summary())
            self.assertEqual(r_vlm.arch_family, "vlm_text_swiglu_moe")
            self.assertEqual(r_vlm.model_spec.activation, "geglu")

    def test_rejects_dense_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_sharded_checkpoint(
                Path(tmp) / "llama_dense",
                {
                    "model_type": "llama",
                    "architectures": ["LlamaForCausalLM"],
                    "num_hidden_layers": 2,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                },
                {
                    "model.layers.0.mlp.gate_proj.weight": torch.zeros((512, 256), dtype=torch.bfloat16),
                    "model.layers.0.mlp.up_proj.weight": torch.zeros((512, 256), dtype=torch.bfloat16),
                    "model.layers.0.mlp.down_proj.weight": torch.zeros((256, 512), dtype=torch.bfloat16),
                },
            )
            with self.assertRaises(UnsupportedModelError) as ctx:
                MoEQuantizer.from_pretrained(p)
            self.assertIn("dense", str(ctx.exception).lower())

    def test_rejects_already_quantized_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            t = _make_moe_tensors(
                template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[0],
                num_experts=4,
                hidden=256,
                inter=128,
            )
            # Case A: quantization_config in config.json
            p_cfg = _write_sharded_checkpoint(
                base / "awq_model",
                {
                    "model_type": "qwen3_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "quantization_config": {"quant_method": "fp8"},
                },
                t,
            )
            with self.assertRaises(UnsupportedModelError) as ctx_a:
                MoEQuantizer.from_pretrained(p_cfg)
            self.assertIn("already quantized", str(ctx_a.exception).lower())

            # Case B: uint8 weights without config marker
            t_u8 = _make_moe_tensors(
                template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[0],
                num_experts=4,
                hidden=256,
                inter=128,
                dtype=torch.uint8,
            )
            p_u8 = _write_sharded_checkpoint(
                base / "u8_model",
                {
                    "model_type": "qwen3_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                },
                t_u8,
            )
            with self.assertRaises(UnsupportedModelError) as ctx_b:
                MoEQuantizer.from_pretrained(p_u8)
            self.assertIn("dtype", str(ctx_b.exception).lower())

    def test_rejects_fused_3d_and_non_gated_and_bad_act_and_bad_dims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # Fused 3D experts
            p_fused = _write_sharded_checkpoint(
                base / "fused_moe",
                {
                    "model_type": "fused_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                },
                {
                    "model.layers.0.mlp.experts.gate_up_proj": torch.zeros((4, 256, 256), dtype=torch.bfloat16),
                    "model.layers.0.mlp.experts.down_proj": torch.zeros((4, 256, 128), dtype=torch.bfloat16),
                },
            )
            with self.assertRaises(UnsupportedModelError) as ctx_f:
                MoEQuantizer.from_pretrained(p_fused)
            self.assertIn("fused", str(ctx_f.exception).lower())

            # Non-gated 2-projection MoE
            p_ng = _write_sharded_checkpoint(
                base / "nongated_moe",
                {
                    "model_type": "switch_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                },
                {
                    "model.layers.0.mlp.experts.0.fc1.weight": torch.zeros((128, 256), dtype=torch.bfloat16),
                    "model.layers.0.mlp.experts.0.fc2.weight": torch.zeros((256, 128), dtype=torch.bfloat16),
                },
            )
            with self.assertRaises(UnsupportedModelError) as ctx_ng:
                MoEQuantizer.from_pretrained(p_ng)
            self.assertIn("non-gated", str(ctx_ng.exception).lower())

            # Unsupported activation
            t_ok = _make_moe_tensors(
                template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[0],
                num_experts=4,
                hidden=256,
                inter=128,
            )
            p_act = _write_sharded_checkpoint(
                base / "bad_act",
                {
                    "model_type": "custom_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "hidden_act": "squared_relu",
                },
                t_ok,
            )
            with self.assertRaises(UnsupportedModelError) as ctx_act:
                MoEQuantizer.from_pretrained(p_act)
            self.assertIn("activation", str(ctx_act.exception).lower())

            # Incompatible geometry (hidden=300 not divisible by 8*16=128)
            t_bad_dim = _make_moe_tensors(
                template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                projs={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
                layers=[0],
                num_experts=4,
                hidden=300,
                inter=128,
            )
            p_dim = _write_sharded_checkpoint(
                base / "bad_dim",
                {
                    "model_type": "custom_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 300,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                },
                t_bad_dim,
            )
            with self.assertRaises(UnsupportedModelError) as ctx_dim:
                MoEQuantizer.from_pretrained(p_dim)
            self.assertIn("8-group", str(ctx_dim.exception).lower())

            # Missing one expert projection
            t_inc = dict(t_ok)
            del t_inc["model.layers.0.mlp.experts.3.down_proj.weight"]
            p_inc = _write_sharded_checkpoint(
                base / "incomplete_moe",
                {
                    "model_type": "custom_moe",
                    "num_hidden_layers": 1,
                    "hidden_size": 256,
                    "moe_intermediate_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                },
                t_inc,
            )
            with self.assertRaises(UnsupportedModelError) as ctx_inc:
                MoEQuantizer.from_pretrained(p_inc)
            self.assertIn("incomplete", str(ctx_inc.exception).lower())

            # Legacy .bin only
            p_bin = base / "bin_only"
            p_bin.mkdir()
            write_json(p_bin / "config.json", {"model_type": "mixtral"})
            (p_bin / "pytorch_model.bin").write_bytes(b"stub")
            with self.assertRaises(UnsupportedModelError) as ctx_bin:
                MoEQuantizer.from_pretrained(p_bin)
            self.assertIn(".bin", str(ctx_bin.exception).lower())


if __name__ == "__main__":
    unittest.main()
