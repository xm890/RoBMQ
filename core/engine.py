"""High-level orchestration engine for the 3-stage MoE quantization pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import time
from typing import Any

from bit_selection.cost import estimate_all_layer_costs
from bit_selection.ilp import BudgetILPAllocator
from bit_selection.plan import load_bit_plan, save_bit_plan
from calib.collector import PyTorchCollector
from calib.corpus import validate_acts_dir
from core.checkpoint import CheckpointSource
from core.config import PipelineConfig
from core.io import RecipeGuard, digest_file, file_lock, read_json
from core.logging import init_logger
from quantization.exporter import CheckpointExporter
from quantization.scale_search import BitAwareAWQSearcher

logger = init_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class EngineResult:
    """Structured outcome returned by ``QuantizationEngine.run()``."""

    output_dir: Path
    export_summary: dict[str, Any]
    stage_seconds: dict[str, float] = field(default_factory=dict)


class QuantizationEngine:
    """Stateful orchestrator executing Stage 1 -> Stage 2 -> Stage 3 quantization."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.spec = config.model_spec
        self.source = CheckpointSource(config.bf16_dir, self.spec)

    @property
    def native_output_dir(self) -> Path:
        return self.config.output_dir if self.config.output_dir is not None else (self.config.work_dir / "native")

    def _build_signature(self) -> dict[str, Any]:
        cfg = self.config
        sig: dict[str, Any] = {
            "format": "robmq_v1",
            "model": self.spec.to_dict(),
            "source_sha256": digest_file(self.source.index_anchor),
            "bf16": str(cfg.bf16_dir),
            "acts": str(cfg.calib.acts_dir) if cfg.calib.acts_dir else None,
            "corpus": str(cfg.calib.corpus_path) if cfg.calib.corpus_path else None,
            "target_bits": cfg.bit_selection.target_bits,
            "cold_min_bits": cfg.bit_selection.cold_min_bits,
            "layer_min_bits": cfg.bit_selection.layer_min_bits,
        }
        if cfg.calib.acts_dir is not None:
            sig["meta_sha256"] = digest_file(cfg.calib.acts_dir / "meta.pt")
        return sig

    def preflight(self) -> RecipeGuard:
        """Validate source checkpoint, inputs, configs, recipe signature, and disk headroom."""
        cfg = self.config
        cfg.validate(project_root=PROJECT_ROOT)
        self.source.check()
        logger.info(
            "ModelSpec verified: name=%s, routed=%d (%d..%d), experts=%d, top_k=%d, "
            "dims=%d/%d, group=%d, bits=%s",
            self.spec.name,
            len(self.spec.routed_layers),
            self.spec.routed_layers[0],
            self.spec.routed_layers[-1],
            self.spec.num_experts,
            self.spec.top_k,
            self.spec.hidden_size,
            self.spec.moe_intermediate_size,
            self.spec.group_size,
            self.spec.candidate_bits,
        )

        if cfg.calib.acts_dir is not None:
            validate_acts_dir(cfg.calib.acts_dir, self.spec)
            logger.info("Calibration acts verified: %s", cfg.calib.acts_dir)

        guard = RecipeGuard(cfg.work_dir, self._build_signature())
        guard.verify_before_write()

        probe_dir = self.native_output_dir if self.native_output_dir.exists() else self.native_output_dir.parent
        while not probe_dir.exists() and probe_dir != probe_dir.parent:
            probe_dir = probe_dir.parent
        free_gb = shutil.disk_usage(probe_dir).free / (1024**3)
        est_expert_gb = (
            self.spec.num_experts
            * len(self.spec.routed_layers)
            * self.spec.params_per_expert
            * cfg.bit_selection.target_bits
            / 8.0
            / (1024**3)
        )
        logger.info(
            "Disk preflight: free=%.1f GiB, estimated expert payload=~%.2f GiB",
            free_gb,
            est_expert_gb,
        )
        return guard

    def run_calibration(self) -> Path:
        """Stage 1: Return pre-collected acts dir or capture activations with PyTorchCollector."""
        if self.config.calib.acts_dir is not None:
            return self.config.calib.acts_dir
        assert self.config.calib.corpus_path is not None
        acts_dir = self.config.work_dir / "acts"
        if not acts_dir.exists():
            PyTorchCollector(self.spec, self.config.calib).collect(
                self.config.bf16_dir, self.config.calib.corpus_path, acts_dir
            )
        validate_acts_dir(acts_dir, self.spec)
        return acts_dir

    def run_bit_selection(self, acts_dir: Path) -> dict[str, Any]:
        """Stage 2: Estimate RTN block-output sensitivity costs and solve global constrained ILP."""
        plan_path = self.config.work_dir / "expert_bit_plan.json"
        if plan_path.is_file():
            return load_bit_plan(plan_path, self.spec)
        reports = estimate_all_layer_costs(
            self.config.bf16_dir,
            self.spec,
            acts_dir,
            self.config.work_dir / "ilp_cost",
            self.config.bit_selection,
            workers=self.config.workers,
        )
        plan = BudgetILPAllocator().allocate(reports, self.spec, self.config.bit_selection)
        save_bit_plan(plan, plan_path)
        return plan

    def run_scale_search(self, acts_dir: Path, plan: dict[str, Any]) -> Path:
        """Stage 3a: Run bit-aware multi-domain layer-shared AWQ scale search."""
        searcher = BitAwareAWQSearcher(self.config.awq)
        return searcher.search(
            self.config.bf16_dir,
            self.spec,
            acts_dir,
            plan,
            self.config.work_dir / "awq_search",
            workers=self.config.workers,
        )

    def run_quantization(self, acts_dir: Path, scales_path: Path, plan: dict[str, Any]) -> dict[str, Any]:
        """Stage 3b: Run routing-weighted INT-GPTQ and assemble self-contained native checkpoint."""
        exporter = CheckpointExporter(self.spec, self.config.gptq)
        return exporter.export(
            self.config.bf16_dir,
            acts_dir,
            scales_path,
            plan,
            self.config.work_dir,
            workers=self.config.workers,
            native_dir=self.native_output_dir,
        )

    def run(self) -> EngineResult | None:
        """Execute the full validated 3-stage pipeline with file locking and timing telemetry."""
        guard = self.preflight()
        if self.config.dry_run_check:
            logger.info("Dry-run check passed (no GPU compute or output writes performed).")
            return None

        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.config.work_dir / "run.lock"):
            complete_path = self.native_output_dir / "export_complete.json"
            if complete_path.is_file():
                logger.info("Quantized model already complete: %s", complete_path.parent)
                return EngineResult(
                    output_dir=complete_path.parent,
                    export_summary=read_json(complete_path),
                )
            guard.commit()

            timings: dict[str, float] = {}

            t0 = time.monotonic()
            acts_dir = self.run_calibration()
            timings["stage1_calib"] = time.monotonic() - t0

            t0 = time.monotonic()
            plan = self.run_bit_selection(acts_dir)
            timings["stage2_bit_selection"] = time.monotonic() - t0

            t0 = time.monotonic()
            scales_path = self.run_scale_search(acts_dir, plan)
            timings["stage3a_awq_search"] = time.monotonic() - t0

            t0 = time.monotonic()
            summary = self.run_quantization(acts_dir, scales_path, plan)
            timings["stage3b_gptq_export"] = time.monotonic() - t0

            logger.info("Pipeline completed successfully. Timings (s): %s", timings)
            return EngineResult(
                output_dir=self.native_output_dir,
                export_summary=summary,
                stage_seconds=timings,
            )
