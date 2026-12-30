"""Typed, self-validating configuration dataclasses for the 3-stage MoE quantization pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any


@dataclass
class ModelSpec:
    """Architecture and checkpoint tensor layout specification for an unfused gated MoE model."""

    name: str
    num_hidden_layers: int
    routed_layers: list[int]
    draft_layers: list[int]
    num_experts: int
    top_k: int
    hidden_size: int
    moe_intermediate_size: int
    expert_weight_template: str
    proj_names: dict[str, str] = field(
        default_factory=lambda: {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
    )
    activation: str = "swiglu"
    swiglu_limit: float | None = None
    group_size: int = 128
    candidate_bits: tuple[int, ...] = (3, 4)
    scale_dtype: str = "bfloat16"
    modules_to_not_convert: list[str] = field(
        default_factory=lambda: ["lm_head", "self_attn", "mlp.shared_experts", "mlp.gate"]
    )
    requires_runtime: str = "native_lowbit_runtime"
    text_config_key: str | None = None

    def __post_init__(self) -> None:
        self.routed_layers = sorted(int(layer) for layer in self.routed_layers)
        self.draft_layers = sorted(int(layer) for layer in self.draft_layers)
        self.candidate_bits = tuple(sorted(int(b) for b in self.candidate_bits))
        self.validate()

    def validate(self) -> None:
        if not self.routed_layers:
            raise ValueError("ModelSpec.routed_layers must be non-empty")
        if self.num_experts < 2 or self.top_k < 1 or self.top_k > self.num_experts:
            raise ValueError(f"Invalid num_experts={self.num_experts}, top_k={self.top_k}")
        if self.hidden_size % self.group_size or self.moe_intermediate_size % self.group_size:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) and moe_intermediate_size "
                f"({self.moe_intermediate_size}) must be divisible by group_size ({self.group_size})"
            )
        if set(self.proj_names) != {"gate", "up", "down"}:
            raise ValueError("proj_names must define exact keys: gate, up, down")
        if not self.candidate_bits or any(b not in (2, 3, 4) for b in self.candidate_bits):
            raise ValueError(
                f"candidate_bits must be a non-empty subset of (2, 3, 4), got {self.candidate_bits}"
            )

    @property
    def all_expert_layers(self) -> list[int]:
        return sorted(set(self.routed_layers) | set(self.draft_layers))

    @property
    def ordered_projs(self) -> tuple[str, str, str]:
        return (self.proj_names["gate"], self.proj_names["up"], self.proj_names["down"])

    @property
    def params_per_expert(self) -> int:
        return 3 * self.hidden_size * self.moe_intermediate_size

    def weight_name(self, layer: int, expert: int, role_or_proj: str) -> str:
        proj = self.proj_names.get(role_or_proj, role_or_proj)
        return self.expert_weight_template.format(layer=layer, expert=expert, proj=proj)

    def tensor_prefix(self, layer: int, expert: int, role_or_proj: str) -> str:
        name = self.weight_name(layer, expert, role_or_proj)
        if not name.endswith("weight"):
            raise ValueError(f"Expected expert weight key ending in 'weight', got: {name}")
        return name.removesuffix("weight")

    def expert_regex(self) -> re.Pattern[str]:
        s_layer, s_expert, s_proj = "__LAYER__", "__EXPERT__", "__PROJ__"
        escaped = re.escape(
            self.expert_weight_template.format(layer=s_layer, expert=s_expert, proj=s_proj)
        )
        proj_alt = "|".join(re.escape(p) for p in self.ordered_projs)
        pattern = (
            escaped.replace(re.escape(s_layer), r"(\d+)")
            .replace(re.escape(s_expert), r"(\d+)")
            .replace(re.escape(s_proj), f"({proj_alt})")
        )
        return re.compile(f"^{pattern}$")

    def bit_cost(self, bits: int) -> float:
        """Exact physical storage bits per weight including 16-bit scale + b-bit zero per group."""
        return bits + (16.0 + bits) / self.group_size

    @property
    def bit_costs(self) -> dict[int, float]:
        return {b: self.bit_cost(b) for b in self.candidate_bits}

    def expected_shape(self, role_or_proj: str) -> list[int]:
        is_down = role_or_proj in ("down", self.proj_names["down"])
        if is_down:
            return [self.hidden_size, self.moe_intermediate_size]
        return [self.moe_intermediate_size, self.hidden_size]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidate_bits"] = list(self.candidate_bits)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        return cls(**data)


@dataclass
class CalibConfig:
    """Stage 1 configuration for multi-domain calibration activation capture."""

    acts_dir: Path | None = None
    corpus_path: Path | None = None
    dump_per_expert: int = 4096
    max_tokens_per_layer: int = 400_000
    chunk_tokens: int = 512
    max_seq_len: int = 4096

    def validate(self) -> None:
        if (self.acts_dir is None) == (self.corpus_path is None):
            raise ValueError("Specify exactly one of CalibConfig.acts_dir or CalibConfig.corpus_path")
        if self.dump_per_expert < 1 or self.max_tokens_per_layer < 1 or self.max_seq_len < 1:
            raise ValueError("Calibration token limits must be positive")


@dataclass
class BitSelectionConfig:
    """Stage 2 configuration for physical-bit-budget constrained global ILP allocation."""

    target_bits: float = 3.34
    cost_max_tokens: int = 4096
    cold_token_threshold: int = 256
    cold_min_bits: int | None = 3
    layer_min_bits: float | None = None
    ep_size: int | None = None
    ep_max_imbalance: float | None = None
    use_layer_normalized_cost: bool = True

    def validate(self) -> None:
        if self.target_bits <= 0:
            raise ValueError(f"target_bits must be positive, got {self.target_bits}")
        if self.cold_min_bits is not None and self.cold_min_bits <= 0:
            self.cold_min_bits = None


@dataclass
class AWQConfig:
    """Stage 3a configuration for bit-aware multi-domain layer-shared AWQ scaling."""

    num_experts_sample: int = 32
    rows_per_proj: int = 64
    tokens_per_expert: int = 128
    grid_steps: int = 20
    seed: int = 42

    def validate(self) -> None:
        if self.num_experts_sample < 1 or self.rows_per_proj < 1 or self.tokens_per_expert < 1:
            raise ValueError("AWQConfig sample sizes must be positive")


@dataclass
class GPTQConfig:
    """Stage 3b configuration for routing-weighted INT-GPTQ and packed checkpoint export."""

    export_max_tokens: int = 8192
    min_gptq_tokens: int = 256
    damp: float = 0.01
    packer: str = "native_int234_v1"

    def validate(self) -> None:
        if self.export_max_tokens < 1 or self.min_gptq_tokens < 1 or self.damp <= 0:
            raise ValueError("Invalid GPTQConfig numerical parameters")


@dataclass
class PipelineConfig:
    """Top-level configuration binding source checkpoint, output path, and all 3 stages."""

    bf16_dir: Path
    work_dir: Path
    model_spec: ModelSpec
    calib: CalibConfig
    bit_selection: BitSelectionConfig = field(default_factory=BitSelectionConfig)
    awq: AWQConfig = field(default_factory=AWQConfig)
    gptq: GPTQConfig = field(default_factory=GPTQConfig)
    output_dir: Path | None = None
    workers: int | None = None
    dry_run_check: bool = False

    def validate(self, project_root: Path | None = None) -> None:
        self.model_spec.validate()
        self.calib.validate()
        self.bit_selection.validate()
        self.awq.validate()
        self.gptq.validate()
        if self.workers is not None and self.workers < 1:
            raise ValueError("workers must be positive")
        check_dirs = [self.work_dir.expanduser().resolve(strict=False)]
        if self.output_dir is not None:
            check_dirs.append(self.output_dir.expanduser().resolve(strict=False))
        for target_dir in check_dirs:
            if project_root is not None:
                root = project_root.resolve()
                if target_dir == root or root in target_dir.parents:
                    raise ValueError(f"Keep output/work directory outside source directory: {target_dir}")
            for inp in (self.bf16_dir, self.calib.acts_dir, self.calib.corpus_path):
                if inp is not None:
                    p = inp.expanduser().resolve(strict=True)
                    if p == target_dir or p in target_dir.parents:
                        raise ValueError(f"Keep output/work directory separate from input directory: {p}")
