"""Unit tests for Stage 3 (quantization): packing codec roundtrip and routing-weighted GPTQ."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from quantization.awq import fake_quant
from quantization.gptq import quantize_int_gptq, weighted_hessian
from quantization.packing import pack_bits, unpack_bits


class TestQuantization(unittest.TestCase):
    def test_pack_unpack_exact_roundtrip_for_2_3_4_bits(self) -> None:
        rng = np.random.default_rng(99)
        for bits in (2, 3, 4):
            q = rng.integers(0, 1 << bits, size=(16, 64), dtype=np.uint8)
            packed = pack_bits(q, bits)
            self.assertEqual(packed.dtype, np.uint8)
            self.assertTrue(np.array_equal(unpack_bits(packed, bits, q.shape), q))

    def test_routing_weighted_gptq_beats_rtn(self) -> None:
        gen = torch.Generator().manual_seed(11)
        u = torch.randn(256, 8, generator=gen)
        x = u @ torch.randn(8, 128, generator=gen) + 0.05 * torch.randn(256, 128, generator=gen)
        w = torch.randn(64, 128, generator=gen) * 0.1
        rw = torch.ones(256)

        y_ref = x @ w.T
        w_rtn = fake_quant(w, group_size=16, bits=3, scale_dtype=torch.bfloat16)
        err_rtn = float((y_ref - x @ w_rtn.T).square().mean())

        h = weighted_hessian(x, rw)
        w_gptq, _, _, _ = quantize_int_gptq(w, 3, 16, h, damp=0.01, scale_dtype=torch.bfloat16)
        err_gptq = float((y_ref - x @ w_gptq.T).square().mean())
        self.assertLess(err_gptq, err_rtn)


if __name__ == "__main__":
    unittest.main()
