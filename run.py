"""Command-line interface for ``RoBMQ``.

Commands:
  python run.py check <model_dir>                     # Zero-copy architecture compatibility gate
  python run.py calib --domains-config <cfg> -o <dir> # Stage 1: Multi-domain calibration corpus builder
  python run.py quantize <model_dir> -o <output_dir>  # Full 3-stage mixed-precision quantization
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from pipeline import MoEQuantizer, QuantConfig
from calib.corpus import DomainSpec, build_multidomain_corpus
from core.compatibility import check_compatibility
from core.logging import init_logger
from core.exceptions import ConfigValidationError, MoEQuantError, UnsupportedModelError
from core.presets import PRESETS

logger = init_logger(__name__)


def _parse_bits(text: str | None) -> tuple[int, ...] | None:
    if not text:
        return None
    bits = tuple(sorted(int(x.strip()) for x in text.split(",") if x.strip()))
    if not bits or any(b not in (2, 3, 4) for b in bits):
        raise ValueError(f"--candidate-bits must be a comma-separated subset of 2,3,4, got: {text!r}")
    return bits


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_compatibility(
        args.model,
        group_size=args.group_size,
        candidate_bits=_parse_bits(args.candidate_bits),
        model_config=args.model_config,
        raise_on_error=False,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(report.summary())
    return 0 if report.compatible else 2


def _cmd_calib(args: argparse.Namespace) -> int:
    raw_cfg = json.loads(Path(args.domains_config).read_text(encoding="utf-8"))
    domains = [DomainSpec(**item) for item in raw_cfg["domains"]]
    manifest_path = build_multidomain_corpus(
        domains,
        args.output,
        excluded_texts=raw_cfg.get("excluded_texts"),
        enable_diversity_ranking=bool(raw_cfg.get("enable_diversity_ranking", True)),
        seed=int(raw_cfg.get("seed", 42)),
    )
    logger.info("Multi-domain calibration corpus manifest written -> %s", manifest_path)
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    cfg = QuantConfig.from_json(args.config) if args.config else QuantConfig.from_preset(args.preset)
    overrides: dict[str, object] = {}
    if args.target_bits is not None:
        overrides["target_bits"] = args.target_bits
    if args.candidate_bits is not None:
        overrides["candidate_bits"] = _parse_bits(args.candidate_bits)
    if args.group_size is not None:
        overrides["group_size"] = args.group_size
    if args.cold_min_bits is not None:
        overrides["cold_min_bits"] = args.cold_min_bits if args.cold_min_bits > 0 else None
    if args.layer_min_bits is not None:
        overrides["layer_min_bits"] = args.layer_min_bits
    if args.ep_size is not None:
        overrides["ep_size"] = args.ep_size
    if args.ep_max_imbalance is not None:
        overrides["ep_max_imbalance"] = args.ep_max_imbalance
    if args.workers is not None:
        overrides["workers"] = args.workers
    if overrides:
        cfg.update(**overrides)

    try:
        quantizer = MoEQuantizer.from_pretrained(
            args.model,
            config=cfg,
            model_config=args.model_config,
        )
        print(quantizer.compatibility_report.summary())
        result = quantizer.quantize(
            output_dir=args.output,
            calibration_data=args.calib,
            work_dir=args.work,
            keep_intermediate=args.keep_intermediate,
            dry_run=args.check,
        )
        print(result.summary())
        return 0
    except UnsupportedModelError as exc:
        print(f"ERROR [UnsupportedModel]: {exc}", file=sys.stderr)
        return 2
    except (ConfigValidationError, MoEQuantError) as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python run.py",
        description="RoBMQ: Routing-Weighted Budget-Optimal MoE Quantization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check", help="Inspect whether a model's network structure is supported")
    p_chk.add_argument("model", help="Path to source BF16/FP16 HuggingFace checkpoint directory")
    p_chk.add_argument("--group-size", type=int, default=None, help="Verify compatibility with a specific group_size")
    p_chk.add_argument("--candidate-bits", default=None, help="Candidate bit-widths, e.g. 3,4 or 2,3,4")
    p_chk.add_argument("--model-config", default=None, help="Optional custom ModelSpec JSON override")
    p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON compatibility report")
    p_chk.set_defaults(func=_cmd_check)

    p_cal = sub.add_parser("calib", help="Stage 1: Build a multi-domain, leakage-checked calibration corpus")
    p_cal.add_argument("--domains-config", required=True, help="JSON config listing domain sources and token quotas")
    p_cal.add_argument("-o", "--output", required=True, help="Destination corpus directory")
    p_cal.set_defaults(func=_cmd_calib)

    p_q = sub.add_parser("quantize", help="Inspect -> configure -> run 3-stage quantization -> output model")
    p_q.add_argument("model", help="Path to source BF16/FP16 MoE checkpoint directory")
    p_q.add_argument("-o", "--output", required=True, help="Output directory for the final quantized model")
    p_q.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="balanced",
        help="Built-in quantization profile (default: balanced)",
    )
    p_q.add_argument("--config", default=None, help="Optional QuantConfig JSON overriding --preset")
    p_q.add_argument("--model-config", default=None, help="Optional custom ModelSpec JSON override")
    p_q.add_argument(
        "--calib",
        default="builtin",
        help="Calibration source: 'builtin' (default), acts/ dir, corpus dir, or .jsonl file",
    )
    p_q.add_argument("--target-bits", type=float, default=None, help="Global mean physical bit budget")
    p_q.add_argument("--candidate-bits", default=None, help="Candidate bit-widths, e.g. 3,4 or 2,3,4")
    p_q.add_argument("--group-size", type=int, default=None, help="Quantization group size (default: 128)")
    p_q.add_argument("--cold-min-bits", type=int, default=None, help="Minimum bit-width for cold experts (0 disables)")
    p_q.add_argument("--layer-min-bits", type=float, default=None, help="Optional per-layer minimum mean physical bits")
    p_q.add_argument("--ep-size", type=int, default=None, help="Optional EP world size for shard byte balance")
    p_q.add_argument("--ep-max-imbalance", type=float, default=None, help="Max allowed bit spread across EP shards")
    p_q.add_argument("--workers", type=int, default=None, help="Parallel GPU workers (default: visible GPUs)")
    p_q.add_argument("--work", default=None, help="Optional explicit staging/resume directory")
    p_q.add_argument("--keep-intermediate", action="store_true", help="Keep staging artifacts after export")
    p_q.add_argument("--check", action="store_true", help="Dry-run compatibility & preflight checks only")
    p_q.set_defaults(func=_cmd_quantize)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
