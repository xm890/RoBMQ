"""Unit tests for Stage 1 (calib): multi-domain corpus, RoutingRecorder, and collector."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from calib.collector import collect_from_module
from calib.corpus import (
    DomainSpec,
    build_multidomain_corpus,
    iter_corpus_rows,
    rank_by_lexical_diversity,
    validate_acts_dir,
)
from calib.recorder import RoutingRecorder
from core.config import ModelSpec


class _ToyMoEModel(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 128, num_experts: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.model = nn.Module()
        layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.gate = nn.Linear(hidden, num_experts, bias=False)
            layers.append(layer)
        self.model.layers = layers

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            _ = layer.mlp.gate(x)
        return x


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (abs(hash(w)) % 120) for w in text.split()]


class TestCalib(unittest.TestCase):
    def test_lexical_diversity_prefers_rich_text(self) -> None:
        texts = [
            "the the the the the the the the the the",
            "quantum entanglement tensor decomposition matrix eigenvalue spectrum",
            "the and of to the and of to the and",
        ]
        self.assertEqual(rank_by_lexical_diversity(texts)[0], 1)

    def test_multidomain_corpus_and_collision_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code_src = root / "code.jsonl"
            math_src = root / "math.jsonl"
            code_rows = [
                {"text": f"def f_{i}(x): return x * {i} " + " ".join(f"v{j}" for j in range(30))}
                for i in range(12)
            ]
            math_rows = [
                {"instruction": f"Solve x + {i} = {2 * i}", "output": f"Answer {i} " + " ".join(f"t{j}" for j in range(30))}
                for i in range(12)
            ]
            code_src.write_text("\n".join(json.dumps(r) for r in code_rows) + "\n", encoding="utf-8")
            math_src.write_text("\n".join(json.dumps(r) for r in math_rows) + "\n", encoding="utf-8")

            out_dir = root / "corpus"
            manifest_path = build_multidomain_corpus(
                [
                    DomainSpec(name="code", path=code_src, kind="text", calib_tokens=160, heldout_tokens=40, min_tokens=10),
                    DomainSpec(name="math", path=math_src, kind="instruction", calib_tokens=160, heldout_tokens=40, min_tokens=10),
                ],
                out_dir,
                excluded_texts=[code_rows[0]["text"]],
                enable_diversity_ranking=True,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["domains"]["code"]["evaluation_collisions_excluded"], 1)
            rows = list(iter_corpus_rows(out_dir))
            self.assertEqual({d for _, _, d in rows}, {"code", "math"})
            self.assertTrue(all(code_rows[0]["text"] != t for t, _, _ in rows))

    def test_routing_recorder_quota_and_collector(self) -> None:
        spec = ModelSpec(
            name="toy",
            num_hidden_layers=2,
            routed_layers=[0, 1],
            draft_layers=[],
            num_experts=4,
            top_k=2,
            hidden_size=128,
            moe_intermediate_size=128,
            expert_weight_template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            group_size=128,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_dir = root / "rec"
            rec = RoutingRecorder(rec_dir, num_experts=4, top_k=2, hidden_size=128, dump_per_expert=5, chunk_tokens=4)
            for layer in (0, 1):
                rec.record(layer, torch.randn(10, 128), torch.tensor([[0, 1]] * 10), torch.full((10, 2), 0.5))
                rec.record(layer, torch.randn(6, 128), torch.tensor([[2, 3]] * 6), torch.full((6, 2), 0.5))
            meta = rec.finalize(expected_layers=[0, 1])
            self.assertEqual(meta[0]["tokens"], 16)
            self.assertEqual(int(meta[0]["dumped_per_expert"][0]), 5)
            validate_acts_dir(rec_dir, spec)

            corpus = root / "corpus.jsonl"
            corpus.write_text(
                "\n".join(json.dumps({"text": " ".join(f"w{(i*17+j)%90}" for j in range(25))}) for i in range(8)) + "\n",
                encoding="utf-8",
            )
            pt_dir = root / "pt_acts"
            torch.manual_seed(7)
            pt_meta = collect_from_module(
                _ToyMoEModel(), _DummyTokenizer(), corpus, pt_dir, spec, device="cpu", dump_per_expert=50
            )
            self.assertEqual(pt_meta[0]["tokens"], 200)
            validate_acts_dir(pt_dir, spec, require_all_experts=False)


if __name__ == "__main__":
    unittest.main()
