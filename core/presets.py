"""Built-in quantization profile presets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.exceptions import ConfigValidationError


@dataclass(frozen=True)
class QuantPreset:
    """Named preset bundling validated mixed-precision quantization parameters."""

    name: str
    description: str
    target_bits: float
    candidate_bits: tuple[int, ...]
    cold_min_bits: int | None

    def to_overrides(self) -> dict[str, Any]:
        return {
            "target_bits": self.target_bits,
            "candidate_bits": self.candidate_bits,
            "cold_min_bits": self.cold_min_bits,
        }


PRESETS: dict[str, QuantPreset] = {
    "high_quality": QuantPreset(
        name="high_quality",
        description="Near-4bit fidelity (~3.60 bit/weight, 3/4-bit mix, zero 2-bit experts).",
        target_bits=3.60,
        candidate_bits=(3, 4),
        cold_min_bits=3,
    ),
    "balanced": QuantPreset(
        name="balanced",
        description="Recommended accuracy/size trade-off (~3.34 bit/weight, 3/4-bit mix).",
        target_bits=3.34,
        candidate_bits=(3, 4),
        cold_min_bits=3,
    ),
    "compact": QuantPreset(
        name="compact",
        description="Aggressive VRAM compression (~3.00 bit/weight, 2/3/4-bit mix).",
        target_bits=3.00,
        candidate_bits=(2, 3, 4),
        cold_min_bits=3,
    ),
}


def list_presets() -> dict[str, str]:
    """Return a mapping of preset name -> human-readable description."""
    return {name: p.description for name, p in PRESETS.items()}


def get_preset(name: str) -> QuantPreset:
    """Look up a built-in quantization preset by name."""
    key = name.strip().lower()
    if key not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise ConfigValidationError(f"Unknown quantization preset '{name}'. Available: {available}")
    return PRESETS[key]
