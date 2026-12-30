"""End-to-end tests for the ``moe_quant`` Python SDK, CLI, and RecipeGuard."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from core.exceptions import CalibrationDataError, ConfigValidationError, UnsupportedModelError
from core.presets import list_presets
from pipeline import MoEQuantizer, QuantConfig, quantize_model
from calib.recorder import RoutingRecorder
from run import main as cli_main
from core.io import INDEX_FILE, RecipeGuard, write_json


def _build_mini_moe_and_acts(root: Path) -> tuple[Path, Path]:
    bf16_dir = root / "mini_bf16"
    acts_dir = root / "acts"
    bf16_dir.mkdir(parents=True)
    acts_dir.mkdir(parents=True)

    hidden, inter, num_experts, top_k = 256, 128, 6, 2
    write_json(
        bf16_dir / "config.json",
        {
            "model_type": "mini_moe",
            "architectures": ["MiniMoeForCausalLM"],
            "num_hidden_layers": 3,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "hidden_act": "silu",
        },
    )

    gen = torch.Generator().manual_seed(7)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(32, hidden, generator=gen, dtype=torch.bfloat16) * 0.05,
        "lm_head.weight": torch.randn(32, hidden, generator=gen, dtype=torch.bfloat16) * 0.05,
    }
    for layer in (1, 2):
        for e in range(num_experts):
            tensors[f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"] = (
                torch.randn(inter, hidden, generator=gen, dtype=torch.bfloat16) * 0.08
            )
            tensors[f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight"] = (
                torch.randn(inter, hidden, generator=gen, dtype=torch.bfloat16) * 0.08
            )
            tensors[f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight"] = (
                torch.randn(hidden, inter, generator=gen, dtype=torch.bfloat16) * 0.08
            )
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(bf16_dir / shard))
    write_json(
        bf16_dir / INDEX_FILE,
        {"metadata": {"total_size": 0}, "weight_map": {k: shard for k in tensors}},
    )

    rec = RoutingRecorder(
        acts_dir,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden,
        dump_per_expert=128,
        max_tokens_per_layer=256,
        chunk_tokens=64,
    )
    for layer in (1, 2):
        n_tok = 96
        x = torch.randn(n_tok, hidden, generator=gen, dtype=torch.bfloat16)
        logits = torch.randn(n_tok, num_experts, generator=gen)
        logits[:, -1] -= 3.5
        logits[:2, -1] += 8.0  # cold expert with 2 hits
        w, ids = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        rec.record(layer, x, ids, w)
    rec.finalize(expected_layers=[1, 2])
    return bf16_dir, acts_dir


class TestSDKEndToEnd(unittest.TestCase):
    def test_recipe_guard_detects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            g1 = RecipeGuard(work, {"target_bits": 3.34})
            g1.commit()
            RecipeGuard(work, {"target_bits": 3.34}).verify_before_write()
            with self.assertRaises(ValueError):
                RecipeGuard(work, {"target_bits": 3.00}).verify_before_write()

    def test_quant_config_presets_and_validation(self) -> None:
        self.assertEqual(set(list_presets()), {"high_quality", "balanced", "compact"})
        cfg = QuantConfig.from_preset("balanced")
        cfg.update(target_bits=3.50, cold_min_bits=3)
        self.assertEqual(cfg.target_bits, 3.50)

        with self.assertRaises(ConfigValidationError):
            cfg.update(unknown_field=1)
        self.assertEqual(cfg.target_bits, 3.50)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            cfg.to_json(p)
            self.assertEqual(QuantConfig.from_json(p).to_dict(), cfg.to_dict())

    def test_full_sdk_and_cli_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bf16_dir, acts_dir = _build_mini_moe_and_acts(root)

            # 1) Inspect -> configure -> quantize directly into output_dir
            quantizer = MoEQuantizer.from_pretrained(bf16_dir)
            with self.assertRaises(ConfigValidationError):
                quantizer.configure(group_size=128)
            with self.assertRaises(ConfigValidationError):
                quantizer.configure(target_bits=1.0)

            quantizer.configure(
                candidate_bits=(3, 4),
                target_bits=4.50,
                awq_num_experts=4,
                awq_rows_per_proj=16,
                awq_tokens_per_expert=16,
                awq_grid_steps=4,
                gptq_max_tokens=32,
                gptq_min_tokens=4,
                cold_token_threshold=4,
                cold_min_bits=3,
                workers=1,
            )

            dry = quantizer.quantize(root / "dry_out", calibration_data=acts_dir, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertFalse((root / "dry_out").exists())

            out_model = root / "quantized_model"
            res = quantizer.quantize(out_model, calibration_data=acts_dir)
            self.assertEqual(res.model_dir, out_model.resolve())
            self.assertIsNone(res.work_dir)
            self.assertTrue((out_model / "native_lowbit.json").is_file())
            self.assertTrue((out_model / "expert_bit_plan.json").is_file())
            self.assertTrue((out_model / "export_complete.json").is_file())
            self.assertTrue((out_model / INDEX_FILE).is_file())
            self.assertFalse((root / f".{out_model.name}.qopt_work").exists())
            self.assertLessEqual(res.mean_bits_per_weight, 4.50 + 1e-6)

            # Already-quantized output is rejected
            with self.assertRaises(UnsupportedModelError):
                MoEQuantizer.from_pretrained(out_model)

            # 2) One-call quantize_model + CLI check / quantize
            out2 = root / "one_call_out"
            res2 = quantize_model(
                bf16_dir,
                out2,
                calibration_data=acts_dir,
                candidate_bits=(2, 3, 4),
                target_bits=4.30,
                group_size=16,
                awq_num_experts=4,
                awq_rows_per_proj=16,
                awq_tokens_per_expert=16,
                awq_grid_steps=4,
                gptq_max_tokens=32,
                gptq_min_tokens=4,
                cold_token_threshold=4,
                cold_min_bits=3,
                workers=1,
            )
            self.assertLessEqual(res2.mean_bits_per_weight, 4.30 + 1e-6)

            self.assertEqual(cli_main(["check", str(bf16_dir), "--json"]), 0)
            self.assertEqual(cli_main(["check", str(out2)]), 2)

            cfg_file = root / "cli_cfg.json"
            QuantConfig(
                group_size=16,
                candidate_bits=(3, 4),
                target_bits=4.50,
                awq_num_experts=4,
                awq_rows_per_proj=16,
                awq_tokens_per_expert=16,
                awq_grid_steps=4,
                gptq_max_tokens=32,
                gptq_min_tokens=4,
                cold_token_threshold=4,
                cold_min_bits=3,
                workers=1,
            ).to_json(cfg_file)
            out3 = root / "cli_out"
            self.assertEqual(
                cli_main(["quantize", str(bf16_dir), "-o", str(out3), "--config", str(cfg_file), "--calib", str(acts_dir)]),
                0,
            )
            self.assertTrue((out3 / "export_complete.json").is_file())

            with self.assertRaises(CalibrationDataError):
                quantizer.quantize(root / "bad_out", calibration_data=root / "missing_calib")


if __name__ == "__main__":
    unittest.main()
