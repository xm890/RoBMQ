"""Asymmetric group-wise INT2/3/4 operators and AutoAWQ INT4 packing utilities."""
from __future__ import annotations

import torch

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(name: str | torch.dtype) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    key = name.lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported scale_dtype: {name}")
    return _DTYPE_MAP[key]


def quantize_rtn(
    w: torch.Tensor,
    group_size: int = 128,
    *,
    bits: int = 4,
    scale_dtype: str | torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-wise min/max RTN quantization supporting 2, 3, and 4 bits."""
    if bits not in (2, 3, 4) or w.ndim != 2 or group_size < 1 or w.shape[1] % group_size:
        raise ValueError(f"Invalid INT{bits} group_size={group_size} for shape={tuple(w.shape)}")
    s_dtype = resolve_dtype(scale_dtype)
    levels = (1 << bits) - 1
    g = w.float().reshape(w.shape[0], -1, group_size)
    lo = torch.minimum(g.amin(-1), torch.zeros_like(g[..., 0]))
    hi = torch.maximum(g.amax(-1), torch.zeros_like(g[..., 0]))
    scale = ((hi - lo) / levels).clamp_min(1e-8).to(s_dtype)
    zp = (-lo / scale.float()).round().clamp(0, levels).to(torch.uint8)
    q = (g / scale.float().unsqueeze(-1) + zp.unsqueeze(-1)).round().clamp(0, levels).to(torch.uint8)
    return q.reshape_as(w), scale, zp


def dequantize_rtn(
    q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    g = q.float().reshape(q.shape[0], -1, group_size)
    return ((g - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)).reshape_as(q)


def fake_quant(
    w: torch.Tensor,
    group_size: int = 128,
    *,
    bits: int = 4,
    scale_dtype: str | torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    q, scales, zeros = quantize_rtn(w, group_size, bits=bits, scale_dtype=scale_dtype)
    return dequantize_rtn(q, scales, zeros, group_size).to(w.dtype)


def pack_awq(values: torch.Tensor) -> torch.Tensor:
    """Pack [K, N] unsigned 4-bit nibbles into AutoAWQ INT32 output-channel order."""
    if values.ndim != 2 or values.shape[1] % 8:
        raise ValueError(f"AWQ packed dimension must be divisible by 8, got {tuple(values.shape)}")
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=values.device)
    v = values.reshape(values.shape[0], -1, 8)[:, :, order].to(torch.int64)
    shifts = torch.arange(8, device=v.device, dtype=torch.int64) * 4
    return torch.sum(v << shifts, dim=-1).to(torch.int32).contiguous()


def unpack_awq(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device, dtype=torch.int64) * 4
    v = (packed.to(torch.int64).unsqueeze(-1) >> shifts) & 15
    reverse = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=v.device)
    return v[:, :, reverse].reshape(packed.shape[0], -1).to(torch.uint8)


def export_awq(
    w: torch.Tensor,
    group_size: int = 128,
    *,
    scale_dtype: str | torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    q, scales, zeros = quantize_rtn(w, group_size, bits=4, scale_dtype=scale_dtype)
    return {
        "qweight": pack_awq(q.T.contiguous()).cpu(),
        "scales": scales.T.contiguous().cpu(),
        "qzeros": pack_awq(zeros.T.contiguous()).cpu(),
    }
