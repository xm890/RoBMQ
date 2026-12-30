"""Routing-weighted asymmetric INT-GPTQ second-order error compensation engine."""
from __future__ import annotations

from typing import Callable

import torch

from core.checkpoint import expert_hidden
from core.config import GPTQConfig, ModelSpec
from .awq import resolve_dtype
from .packing import NativeInt234Packer


def weighted_hessian(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Routing-weight-squared Hessian H = (X * w)^T (X * w)."""
    xw = x * w[:, None]
    return xw.t() @ xw


def _int_grid(wg: torch.Tensor, bits: int, scale_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    maxq = (1 << bits) - 1
    s = ((wg.amax(-1) - wg.amin(-1)).clamp(min=1e-5) / maxq).to(scale_dtype).float()
    z = (-(wg.amin(-1) / s).round()).clamp(0, maxq)
    return s, z


def gptq_core(
    w_mat: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int,
    start_group_fn: Callable[[torch.Tensor, int], Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]],
    *,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise GPTQ with progressive Cholesky damping for numerical robustness."""
    w = w_mat.clone()
    rows, cols = w.shape
    h = hessian.clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    diag_mean = torch.diag(h).mean()
    damp_val = damp * diag_mean if float(diag_mean) > 0 else damp
    eye = torch.eye(cols, device=w.device, dtype=h.dtype)

    h_inv = None
    for mult in (1.0, 10.0, 100.0):
        try:
            chol = torch.linalg.cholesky(h + (damp_val * mult) * eye)
            h_inv = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)
            break
        except RuntimeError:
            continue
    if h_inv is None:
        raise RuntimeError("Cholesky decomposition failed after progressive damping")

    q_out = torch.zeros_like(w)
    codes = torch.zeros((rows, cols), dtype=torch.long, device=w.device)

    for i1 in range(0, cols, group_size):
        i2 = i1 + group_size
        w1 = w[:, i1:i2].clone()
        h1 = h_inv[i1:i2, i1:i2]
        quant_col = start_group_fn(w1, i1 // group_size)
        err_block = torch.zeros_like(w1)
        for i in range(group_size):
            col = w1[:, i]
            q, code = quant_col(col)
            q_out[:, i1 + i] = q
            codes[:, i1 + i] = code
            err = (col - q) / h1[i, i]
            w1[:, i:] -= err.unsqueeze(1) * h1[i, i:].unsqueeze(0)
            err_block[:, i] = err
        if i2 < cols:
            w[:, i2:] -= err_block @ h_inv[i1:i2, i2:]

    return q_out, codes


def quantize_int_gptq(
    w_mat: torch.Tensor,
    bits: int,
    group_size: int,
    hessian: torch.Tensor | None = None,
    *,
    damp: float = 0.01,
    scale_dtype: str | torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [out, in] matrix via INT-GPTQ (or asymmetric group RTN when H is None)."""
    s_dtype = resolve_dtype(scale_dtype)
    maxq = (1 << bits) - 1
    rows, cols = w_mat.shape

    if hessian is None:
        wg = w_mat.reshape(rows, cols // group_size, group_size)
        scales, zeros = _int_grid(wg, bits, s_dtype)
        codes = ((wg / scales[..., None]).round() + zeros[..., None]).clamp(0, maxq)
        deq = ((codes - zeros[..., None]) * scales[..., None]).reshape(rows, cols)
        return deq, codes.reshape(rows, cols).long(), scales, zeros

    scales = torch.zeros((rows, cols // group_size), device=w_mat.device, dtype=torch.float32)
    zeros = torch.zeros_like(scales)

    def start_group(w1: torch.Tensor, g: int):
        s, z = _int_grid(w1, bits, s_dtype)
        scales[:, g] = s
        zeros[:, g] = z

        def quant_col(col: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q = ((col / s).round() + z).clamp(0, maxq)
            return (q - z) * s, q.long()

        return quant_col

    deq, codes = gptq_core(w_mat, hessian, group_size, start_group, damp=damp)
    return deq, codes, scales, zeros


class RoutingWeightedGPTQQuantizer:
    """Quantizes gated MoE experts with shared [gate, up] Hessian and upstream-compensated down."""

    def __init__(self, spec: ModelSpec, config: GPTQConfig) -> None:
        self.spec = spec
        self.config = config
        self.packer = NativeInt234Packer()

    def quantize_expert(
        self,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        x_scaled: torch.Tensor,
        routing_weights: torch.Tensor,
        bits: int,
        *,
        down_scale: torch.Tensor | None = None,
    ) -> tuple[list[dict[str, torch.Tensor]], bool]:
        w_gate, w_up, w_down = weights
        use_gptq = len(x_scaled) >= self.config.min_gptq_tokens
        h_in = weighted_hessian(x_scaled, routing_weights) if use_gptq else None

        q_gu, codes_gu, scales_gu, zeros_gu = quantize_int_gptq(
            torch.cat([w_gate, w_up], dim=0),
            bits,
            self.spec.group_size,
            h_in,
            damp=self.config.damp,
            scale_dtype=self.spec.scale_dtype,
        )
        n_gate = w_gate.shape[0]
        if use_gptq:
            h_act = expert_hidden(
                q_gu[:n_gate],
                q_gu[n_gate:],
                x_scaled,
                activation=self.spec.activation,
                swiglu_limit=self.spec.swiglu_limit,
                down_scale=down_scale,
            )
            h_down = weighted_hessian(h_act, routing_weights)
        else:
            h_down = None

        _, codes_d, scales_d, zeros_d = quantize_int_gptq(
            w_down,
            bits,
            self.spec.group_size,
            h_down,
            damp=self.config.damp,
            scale_dtype=self.spec.scale_dtype,
        )
        packed = [
            self.packer.pack(codes_gu[:n_gate], scales_gu[:n_gate], zeros_gu[:n_gate], bits, self.spec.scale_dtype),
            self.packer.pack(codes_gu[n_gate:], scales_gu[n_gate:], zeros_gu[n_gate:], bits, self.spec.scale_dtype),
            self.packer.pack(codes_d, scales_d, zeros_d, bits, self.spec.scale_dtype),
        ]
        return packed, (not use_gptq)
