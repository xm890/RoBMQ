"""Native INT2/3/4 tight row-major bit packing with lossless roundtrip verification."""
from __future__ import annotations

import numpy as np
import torch

from .awq import resolve_dtype


def pack_bits(codes: np.ndarray, bits: int) -> np.ndarray:
    arr = np.ascontiguousarray(codes, dtype=np.uint8)
    if bits not in (2, 3, 4) or arr.ndim != 2 or arr.shape[1] % 8 or np.any(arr >= (1 << bits)):
        raise ValueError(f"Invalid native bit-packing arguments: bits={bits}, shape={arr.shape}")
    groups = arr.reshape(-1, 8)
    words = np.zeros(len(groups), dtype=np.uint32)
    for idx in range(8):
        words |= groups[:, idx].astype(np.uint32) << (bits * idx)
    packed = np.empty((len(groups), bits), dtype=np.uint8)
    for idx in range(bits):
        packed[:, idx] = (words >> (8 * idx)) & 255
    return packed.reshape(arr.shape[0], -1)


def unpack_bits(packed: np.ndarray, bits: int, shape: tuple[int, int]) -> np.ndarray:
    groups = np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1, bits)
    words = np.zeros(len(groups), dtype=np.uint32)
    for idx in range(bits):
        words |= groups[:, idx].astype(np.uint32) << (8 * idx)
    codes = np.empty((len(groups), 8), dtype=np.uint8)
    mask = (1 << bits) - 1
    for idx in range(8):
        codes[:, idx] = (words >> (bits * idx)) & mask
    return codes.reshape(shape)


class NativeInt234Packer:
    """Packs 2/3/4-bit integer tensors into tightly packed uint8 with /2^(4-b) scales."""

    format_name = "native_int234_v1"

    def pack(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        bits: int,
        scale_dtype: str | torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        s_dtype = resolve_dtype(scale_dtype)

        def _pack_verified(val: torch.Tensor) -> torch.Tensor:
            raw_u8 = val.to(device="cpu", dtype=torch.uint8).contiguous().numpy()
            packed = pack_bits(raw_u8, bits)
            if not np.array_equal(unpack_bits(packed, bits, raw_u8.shape), raw_u8):
                raise RuntimeError(f"Native {bits}-bit roundtrip verification failed")
            return torch.from_numpy(packed)

        s_out = (scales / float(1 << (4 - bits))).t().contiguous().to(device="cpu", dtype=s_dtype)
        if not bool(torch.isfinite(s_out).all() and (s_out > 0).all()):
            raise ValueError("Non-finite or non-positive quantization scales detected")
        return {
            "qweight": _pack_verified(codes),
            "qzeros": _pack_verified(zeros),
            "scales": s_out,
        }


def pack_native_tensors(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
    scale_dtype: str | torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    return NativeInt234Packer().pack(codes, scales, zeros, bits, scale_dtype)
