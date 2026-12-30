"""High-level Python interface for RoBMQ (Routing-Weighted Budget-Optimal MoE Quantization).

Standard 3-step lifecycle::

    from pipeline import MoEQuantizer, QuantConfig

    # 1. Inspect network structure (raises UnsupportedModelError if incompatible)
    quantizer = MoEQuantizer.from_pretrained("/path/to/bf16_moe_model")

    # 2. Customize quantization settings via QuantConfig / configure()
    cfg = QuantConfig.from_preset("balanced")
    cfg.update(target_bits=3.34, candidate_bits=(3, 4))

    # 3. Quantize and materialize the final self-contained model directory
    result = quantizer.quantize(
        output_dir="/path/to/quantized_model",
        config=cfg,
        calibration_data="builtin",
    )
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from core.compatibility import (
    CompatibilityReport,
    check_compatibility,
    validate_config_for_model,
)
from core.config import (
    AWQConfig,
    BitSelectionConfig,
    CalibConfig,
    GPTQConfig,
    ModelSpec,
    PipelineConfig,
)
from core.engine import QuantizationEngine
from core.io import write_json
from core.logging import init_logger
from core.exceptions import CalibrationDataError, ConfigValidationError
from core.presets import get_preset

logger = init_logger(__name__)

DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "calib" / "default_calib.jsonl"


@dataclass
class QuantConfig:
    """User-facing quantization configuration with validation and preset helpers."""

    # Core physical bit budget & packing format
    target_bits: float = 3.34
    candidate_bits: tuple[int, ...] = (3, 4)
    group_size: int = 128

    # Stage 2: Budget-constrained global ILP bit allocation
    cost_max_tokens: int = 4096
    cold_token_threshold: int = 256
    cold_min_bits: int | None = 3
    layer_min_bits: float | None = None
    ep_size: int | None = None
    ep_max_imbalance: float | None = None
    use_layer_normalized_cost: bool = True

    # Stage 3a: Bit-aware multi-domain layer-shared AWQ scaling
    awq_num_experts: int = 32
    awq_rows_per_proj: int = 64
    awq_tokens_per_expert: int = 128
    awq_grid_steps: int = 20
    awq_seed: int = 42

    # Stage 3b: Routing-weighted INT-GPTQ
    gptq_max_tokens: int = 8192
    gptq_min_tokens: int = 256
    gptq_damp: float = 0.01

    # Stage 1: Calibration & runtime execution
    dump_per_expert: int = 4096
    max_tokens_per_layer: int = 400_000
    max_seq_len: int = 4096
    workers: int | None = None

    def __post_init__(self) -> None:
        self.candidate_bits = tuple(sorted(int(b) for b in self.candidate_bits))
        self.group_size = int(self.group_size)
        self.target_bits = float(self.target_bits)
        if self.cold_min_bits is not None and int(self.cold_min_bits) <= 0:
            self.cold_min_bits = None
        self.validate()

    def validate(self) -> None:
        if not self.candidate_bits or any(b not in (2, 3, 4) for b in self.candidate_bits):
            raise ConfigValidationError(
                f"candidate_bits must be a non-empty subset of (2, 3, 4), got {self.candidate_bits}"
            )
        if self.group_size <= 0 or (self.group_size & (self.group_size - 1)) != 0:
            raise ConfigValidationError(f"group_size must be a positive power of 2, got {self.group_size}")
        if self.target_bits <= 0:
            raise ConfigValidationError(f"target_bits must be positive, got {self.target_bits}")
        if self.gptq_damp <= 0:
            raise ConfigValidationError(f"gptq_damp must be positive, got {self.gptq_damp}")
        if self.workers is not None and self.workers < 1:
            raise ConfigValidationError(f"workers must be >= 1, got {self.workers}")

    @classmethod
    def from_preset(cls, name: str = "balanced", **overrides: Any) -> QuantConfig:
        """Create a ``QuantConfig`` from a built-in preset (high_quality / balanced / compact)."""
        preset = get_preset(name)
        return cls(**{**preset.to_overrides(), **overrides})

    def update(self, **kwargs: Any) -> QuantConfig:
        """Modify configuration fields in place with strict key/value validation and rollback."""
        valid_names = {f.name for f in fields(self)}
        unknown = sorted(set(kwargs) - valid_names)
        if unknown:
            raise ConfigValidationError(
                f"Unknown QuantConfig parameter(s): {unknown}. Valid fields: {sorted(valid_names)}"
            )
        snapshot = asdict(self)
        try:
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.__post_init__()
        except Exception:
            for k, v in snapshot.items():
                setattr(self, k, v)
            raise
        return self

    def copy(self) -> QuantConfig:
        return QuantConfig(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidate_bits"] = list(self.candidate_bits)
        return data

    def to_json(self, path: Path | str) -> Path:
        target = Path(path)
        write_json(target, self.to_dict())
        return target

    @classmethod
    def from_json(cls, path: Path | str) -> QuantConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_pipeline_config(
        self,
        *,
        bf16_dir: Path,
        output_dir: Path,
        work_dir: Path,
        model_spec: ModelSpec,
        acts_dir: Path | None,
        corpus_path: Path | None,
        dry_run: bool = False,
    ) -> PipelineConfig:
        return PipelineConfig(
            bf16_dir=bf16_dir,
            work_dir=work_dir,
            output_dir=output_dir,
            model_spec=model_spec,
            calib=CalibConfig(
                acts_dir=acts_dir,
                corpus_path=corpus_path,
                dump_per_expert=self.dump_per_expert,
                max_tokens_per_layer=self.max_tokens_per_layer,
                max_seq_len=self.max_seq_len,
            ),
            bit_selection=BitSelectionConfig(
                target_bits=self.target_bits,
                cost_max_tokens=self.cost_max_tokens,
                cold_token_threshold=self.cold_token_threshold,
                cold_min_bits=self.cold_min_bits,
                layer_min_bits=self.layer_min_bits,
                ep_size=self.ep_size,
                ep_max_imbalance=self.ep_max_imbalance,
                use_layer_normalized_cost=self.use_layer_normalized_cost,
            ),
            awq=AWQConfig(
                num_experts_sample=self.awq_num_experts,
                rows_per_proj=self.awq_rows_per_proj,
                tokens_per_expert=self.awq_tokens_per_expert,
                grid_steps=self.awq_grid_steps,
                seed=self.awq_seed,
            ),
            gptq=GPTQConfig(
                export_max_tokens=self.gptq_max_tokens,
                min_gptq_tokens=self.gptq_min_tokens,
                damp=self.gptq_damp,
            ),
            workers=self.workers,
            dry_run_check=dry_run,
        )


@dataclass
class QuantizationResult:
    """Structured outcome returned by ``MoEQuantizer.quantize()``."""

    model_dir: Path
    work_dir: Path | None
    mean_bits_per_weight: float
    bit_counts: dict[str, int]
    expert_payload_bytes: int
    total_tensor_bytes: int
    fallback_rtn: int
    stage_seconds: dict[str, float] = field(default_factory=dict)
    export_summary: dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False

    def summary(self) -> str:
        if self.dry_run:
            return f"Dry-run preflight PASSED (target output_dir={self.model_dir})"
        gb_expert = self.expert_payload_bytes / (1024**3)
        gb_total = self.total_tensor_bytes / (1024**3)
        return (
            f"Quantization Complete -> {self.model_dir}\n"
            f"  Mean bits/weight : {self.mean_bits_per_weight:.6f}\n"
            f"  Expert bit mix   : {self.bit_counts}\n"
            f"  Payload size     : {gb_total:.2f} GiB total ({gb_expert:.2f} GiB experts)\n"
            f"  RTN fallbacks    : {self.fallback_rtn}\n"
            f"  Stage timings(s) : { {k: round(v, 2) for k, v in self.stage_seconds.items()} }"
        )


def _is_acts_dir(path: Path) -> bool:
    return path.is_dir() and (path / "meta.pt").is_file() and any(path.glob("layer*_part*.pt"))


def _resolve_calibration_data(
    calibration_data: Path | str | Sequence[str] | dict[str, Sequence[str]] | None,
    staging_work: Path,
) -> tuple[Path | None, Path | None]:
    """Classify calibration input into either ``(acts_dir, None)`` or ``(None, corpus_path)``."""
    if calibration_data is None or (
        isinstance(calibration_data, str) and calibration_data.strip().lower() == "builtin"
    ):
        if not DEFAULT_CALIB_PATH.is_file():
            raise CalibrationDataError(f"Bundled calibration pack missing: {DEFAULT_CALIB_PATH}")
        return None, DEFAULT_CALIB_PATH

    if isinstance(calibration_data, (str, Path)):
        p = Path(calibration_data).expanduser()
        if not p.exists():
            raise CalibrationDataError(f"Calibration data path does not exist: {p}")
        if _is_acts_dir(p):
            return p, None
        if p.is_file() and p.suffix.lower() == ".jsonl":
            return None, p
        if p.is_dir() and ((p / "domains").is_dir() or any(p.glob("*.jsonl"))):
            return None, p
        raise CalibrationDataError(
            f"Unrecognized calibration_data path: {p}. Expected an acts/ directory, "
            "a .jsonl corpus file, a corpus directory, 'builtin', or a list/dict of texts."
        )

    rows: list[dict[str, Any]] = []
    if isinstance(calibration_data, dict):
        for domain, texts in calibration_data.items():
            for idx, text in enumerate(texts):
                if isinstance(text, str) and text.strip():
                    rows.append({"domain": str(domain), "id": f"{domain}_{idx}", "text": text})
    elif isinstance(calibration_data, Sequence):
        for idx, text in enumerate(calibration_data):
            if isinstance(text, str) and text.strip():
                rows.append({"domain": "custom", "id": f"custom_{idx}", "text": text})
    else:
        raise CalibrationDataError(f"Unsupported calibration_data type: {type(calibration_data).__name__}")

    if not rows:
        raise CalibrationDataError("Inline calibration_data contains zero non-empty text samples.")

    staging_work.mkdir(parents=True, exist_ok=True)
    corpus_file = staging_work / "inline_calib.jsonl"
    with corpus_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return None, corpus_file


class MoEQuantizer:
    """High-level facade binding model compatibility gating, config tuning, and export."""

    def __init__(self, model_path: Path, report: CompatibilityReport, config: QuantConfig) -> None:
        assert report.compatible and report.model_spec is not None
        self.model_path = model_path
        self.compatibility_report = report
        self.model_spec = report.model_spec
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path | str,
        *,
        config: QuantConfig | None = None,
        preset: str = "balanced",
        model_config: Path | str | None = None,
    ) -> MoEQuantizer:
        """Inspect a checkpoint's network structure and return a ready quantizer.

        Raises ``UnsupportedModelError`` immediately if the checkpoint is incompatible.
        """
        root = Path(model_path).expanduser()
        report = check_compatibility(
            root,
            group_size=config.group_size if config is not None else None,
            candidate_bits=config.candidate_bits if config is not None else None,
            model_config=model_config,
            raise_on_error=True,
        )
        assert report.model_spec is not None
        spec = report.model_spec

        if config is not None:
            active_cfg = config.copy()
            spec = validate_config_for_model(spec, active_cfg)
        else:
            active_cfg = QuantConfig.from_preset(preset)
            if active_cfg.group_size != spec.group_size:
                active_cfg.update(group_size=spec.group_size)
            min_bpw = spec.bit_cost(min(active_cfg.candidate_bits))
            max_bpw = spec.bit_cost(max(active_cfg.candidate_bits))
            if active_cfg.target_bits < min_bpw or active_cfg.target_bits > max_bpw:
                adjusted = round((min_bpw + max_bpw) / 2.0, 4)
                logger.warning(
                    "Preset target_bits=%.4f is outside feasible range [%.4f, %.4f] for group_size=%d; "
                    "defaulting target_bits=%.4f (override via quantizer.configure(target_bits=...)).",
                    active_cfg.target_bits,
                    min_bpw,
                    max_bpw,
                    spec.group_size,
                    adjusted,
                )
                active_cfg.update(target_bits=adjusted)
            spec = validate_config_for_model(spec, active_cfg)

        report.model_spec = spec
        return cls(root, report, active_cfg)

    def configure(self, config: QuantConfig | None = None, **kwargs: Any) -> MoEQuantizer:
        """Update quantization configuration and re-validate against model geometry."""
        candidate = config.copy() if config is not None else self.config.copy()
        if kwargs:
            candidate.update(**kwargs)
        updated_spec = validate_config_for_model(self.model_spec, candidate)
        self.config = candidate
        self.model_spec = updated_spec
        self.compatibility_report.model_spec = updated_spec
        return self

    def quantize(
        self,
        output_dir: Path | str,
        *,
        calibration_data: Path | str | Sequence[str] | dict[str, Sequence[str]] | None = "builtin",
        config: QuantConfig | None = None,
        work_dir: Path | str | None = None,
        keep_intermediate: bool = False,
        dry_run: bool = False,
    ) -> QuantizationResult:
        """Execute the full 3-stage pipeline and write the quantized model to ``output_dir``."""
        active_cfg = config.copy() if config is not None else self.config.copy()
        active_spec = validate_config_for_model(self.model_spec, active_cfg)

        out_path = Path(output_dir).expanduser().resolve(strict=False)
        auto_staging = work_dir is None
        staging_work = (
            Path(work_dir).expanduser().resolve(strict=False)
            if work_dir is not None
            else (out_path.parent / f".{out_path.name}.qopt_work")
        )

        acts_dir, corpus_path = _resolve_calibration_data(calibration_data, staging_work)
        pipeline_cfg = active_cfg.to_pipeline_config(
            bf16_dir=self.model_path,
            output_dir=out_path,
            work_dir=staging_work,
            model_spec=active_spec,
            acts_dir=acts_dir,
            corpus_path=corpus_path,
            dry_run=dry_run,
        )

        engine = QuantizationEngine(pipeline_cfg)
        eng_result = engine.run()

        if dry_run or eng_result is None:
            if auto_staging and staging_work.exists() and not keep_intermediate:
                shutil.rmtree(staging_work, ignore_errors=True)
            return QuantizationResult(
                model_dir=out_path,
                work_dir=staging_work if keep_intermediate or not auto_staging else None,
                mean_bits_per_weight=active_cfg.target_bits,
                bit_counts={},
                expert_payload_bytes=0,
                total_tensor_bytes=0,
                fallback_rtn=0,
                dry_run=True,
            )

        if auto_staging and not keep_intermediate and staging_work.exists():
            shutil.rmtree(staging_work, ignore_errors=True)
            kept_work: Path | None = None
        else:
            kept_work = staging_work

        summary = eng_result.export_summary
        return QuantizationResult(
            model_dir=eng_result.output_dir,
            work_dir=kept_work,
            mean_bits_per_weight=float(summary["mean_bits_per_weight"]),
            bit_counts=dict(summary["counts"]),
            expert_payload_bytes=int(summary["expert_payload_bytes"]),
            total_tensor_bytes=int(summary["tensor_bytes"]),
            fallback_rtn=int(summary["fallback_rtn"]),
            stage_seconds=dict(eng_result.stage_seconds),
            export_summary=summary,
            dry_run=False,
        )


def quantize_model(
    model_path: Path | str,
    output_dir: Path | str,
    *,
    preset: str = "balanced",
    config: QuantConfig | None = None,
    calibration_data: Path | str | Sequence[str] | dict[str, Sequence[str]] | None = "builtin",
    work_dir: Path | str | None = None,
    keep_intermediate: bool = False,
    dry_run: bool = False,
    model_config: Path | str | None = None,
    **config_overrides: Any,
) -> QuantizationResult:
    """One-call entry point: inspect compatibility -> configure -> quantize -> output model."""
    quantizer = MoEQuantizer.from_pretrained(
        model_path,
        config=config,
        preset=preset,
        model_config=model_config,
    )
    if config_overrides:
        quantizer.configure(**config_overrides)
    return quantizer.quantize(
        output_dir,
        calibration_data=calibration_data,
        work_dir=work_dir,
        keep_intermediate=keep_intermediate,
        dry_run=dry_run,
    )
