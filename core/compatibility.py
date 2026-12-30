"""Zero-copy network architecture inspection and hard compatibility validation.

Inspects HuggingFace / local safetensors checkpoints purely via ``config.json``
and the JSON metadata headers of ``.safetensors`` shards (reading only a few
kilobytes, even for 600 GB+ models) to decide whether a model can be quantized
by this 3-stage MoE mixed-precision pipeline.

Supported architectures (auto-detected):
  - Standard unfused gated MoE (GLM-4/5 MoE, DeepSeek-V2/V3/R1, Qwen2/3-MoE, OLMoE, etc.)
  - Multimodal VLM text-backbone MoE (``model.language_model.layers.*.mlp.experts.*``)
  - Mixtral / Mistral-MoE (``model.layers.*.block_sparse_moe.experts.*.{w1,w3,w2}``)
  - Generic unfused SwiGLU / GeGLU / ReGLU MoE checkpoints (sharded or single-file)

Explicitly rejected with structured ``UnsupportedModelError`` diagnostics:
  - Missing ``config.json`` or non-safetensors (e.g. ``.bin``-only) checkpoints
  - Already-quantized checkpoints (``quantization_config``, ``native_lowbit.json``,
    ``.qweight`` tensors, or FP8/INT8/UINT8/INT32 weight dtypes)
  - Dense (non-MoE) transformers without routed expert layers
  - Fused / 3D / packed expert weights (e.g. ``experts.gate_up_proj``, ``experts.w1_w3``)
  - Non-gated 2-projection MoE layers (missing gate/up/down triplet)
  - Unsupported activation functions
  - Incomplete expert sets, missing shard files, or inconsistent tensor shapes
  - Incompatible ``hidden_size`` / ``moe_intermediate_size`` vs packing 8-group alignment
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import struct
from typing import TYPE_CHECKING, Any

from core.config import ModelSpec
from core.io import INDEX_FILE
from core.exceptions import ConfigValidationError, UnsupportedModelError

if TYPE_CHECKING:
    from pipeline import QuantConfig

FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
QUANTIZED_DTYPES = frozenset({"U8", "I8", "I16", "I32", "U16", "U32", "F8_E4M3", "F8_E5M2", "F4"})
CANDIDATE_GROUP_SIZES = (128, 64, 32, 16)

ACTIVATION_MAP: dict[str, str] = {
    "silu": "swiglu",
    "swiglu": "swiglu",
    "swish": "swiglu",
    "gelu": "geglu",
    "gelu_new": "geglu",
    "gelu_fast": "geglu",
    "gelu_pytorch_tanh": "geglu",
    "geglu": "geglu",
    "relu": "reglu",
    "reglu": "reglu",
}


@dataclass(frozen=True)
class ArchAdapter:
    """Tensor layout descriptor for a supported MoE architecture family."""

    family: str
    template: str
    proj_names: dict[str, str]
    router_regex: str
    default_non_convert: tuple[str, ...]

    def expert_regex(self) -> re.Pattern[str]:
        s_layer, s_expert, s_proj = "__LAYER__", "__EXPERT__", "__PROJ__"
        escaped = re.escape(self.template.format(layer=s_layer, expert=s_expert, proj=s_proj))
        proj_alt = "|".join(re.escape(self.proj_names[r]) for r in ("gate", "up", "down"))
        pattern = (
            escaped.replace(re.escape(s_layer), r"(\d+)")
            .replace(re.escape(s_expert), r"(\d+)")
            .replace(re.escape(s_proj), f"({proj_alt})")
        )
        return re.compile(f"^{pattern}$")


ARCH_ADAPTERS: tuple[ArchAdapter, ...] = (
    ArchAdapter(
        family="vlm_text_swiglu_moe",
        template="model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
        proj_names={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
        router_regex=r"layers\.(\d+)\.mlp\.(?:gate|router)$",
        default_non_convert=("lm_head", "self_attn", "mlp.shared_experts", "mlp.gate", "vision_tower", "visual"),
    ),
    ArchAdapter(
        family="standard_swiglu_moe",
        template="model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
        proj_names={"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
        router_regex=r"layers\.(\d+)\.mlp\.(?:gate|router)$",
        default_non_convert=("lm_head", "self_attn", "mlp.shared_experts", "mlp.gate"),
    ),
    ArchAdapter(
        family="mixtral_moe",
        template="model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}.weight",
        proj_names={"gate": "w1", "up": "w3", "down": "w2"},
        router_regex=r"layers\.(\d+)\.block_sparse_moe\.(?:gate|router)$",
        default_non_convert=("lm_head", "self_attn", "block_sparse_moe.gate"),
    ),
)

_FUSED_EXPERT_PATTERNS = (
    re.compile(r"experts\.(?:gate_up_proj|up_gate_proj|w1_w3|w13|gate_up|fc1_2)"),
    re.compile(r"experts\.\d+\.(?:gate_up_proj|up_gate_proj|w1_w3|w13)"),
    re.compile(r"mlp\.experts\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)(?:\.weight)?$"),
    re.compile(r"block_sparse_moe\.experts\.(?:w1|w2|w3)(?:\.weight)?$"),
)

_NON_GATED_EXPERT_PATTERNS = (
    re.compile(r"experts\.\d+\.(?:fc1|fc2|wi|wo|c_fc|c_proj|dense_h_to_4h|dense_4h_to_h)\.weight$"),
)

_DENSE_MLP_PATTERN = re.compile(r"layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj|fc1|c_fc)\.weight$")
_QUANT_TENSOR_PATTERN = re.compile(r"\.(?:qweight|qzeros|weight_scale_inv|scale_inv|absmax|quant_state)$")


@dataclass
class CheckItem:
    """Single named verification check recorded in ``CompatibilityReport``."""

    name: str
    passed: bool
    detail: str


@dataclass
class CompatibilityReport:
    """Structured compatibility verdict returned by ``check_compatibility()``."""

    compatible: bool
    model_path: str
    model_type: str | None = None
    architectures: list[str] = field(default_factory=list)
    arch_family: str | None = None
    dtype: str | None = None
    model_spec: ModelSpec | None = None
    supported_group_sizes: list[int] = field(default_factory=list)
    checks: list[CheckItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "model_path": self.model_path,
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "arch_family": self.arch_family,
            "dtype": self.dtype,
            "supported_group_sizes": list(self.supported_group_sizes),
            "model_spec": self.model_spec.to_dict() if self.model_spec is not None else None,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks
            ],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        status = "COMPATIBLE" if self.compatible else "UNSUPPORTED"
        lines = [
            f"Model Compatibility Report: [{status}]",
            f"  Path         : {self.model_path}",
            f"  Model Type   : {self.model_type or 'unknown'} (architectures={self.architectures or ['unknown']})",
            f"  Arch Family  : {self.arch_family or 'unrecognized'}",
            f"  Weight Dtype : {self.dtype or 'unknown'}",
        ]
        if self.model_spec is not None:
            s = self.model_spec
            lines.append(
                f"  MoE Topology : routed_layers={len(s.routed_layers)} ({s.routed_layers[0]}..{s.routed_layers[-1]}), "
                f"draft_layers={s.draft_layers}, experts={s.num_experts}, top_k={s.top_k}, "
                f"hidden={s.hidden_size}, moe_inter={s.moe_intermediate_size}, act={s.activation}"
            )
            lines.append(f"  Group Sizes  : supported={self.supported_group_sizes}, selected={s.group_size}")
        lines.append("  Checks:")
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            lines.append(f"    [{mark}] {c.name}: {c.detail}")
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        if self.errors:
            lines.append("  Errors:")
            for err in self.errors:
                lines.append(f"    - {err}")
        return "\n".join(lines)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read ONLY the JSON header of a ``.safetensors`` file without loading weights."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Corrupted safetensors header length ({header_len}) in {path}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def _first_present(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _supported_group_sizes(hidden_size: int, moe_intermediate_size: int) -> list[int]:
    """Compute group sizes satisfying native_int234_v1 8-group packing alignment."""
    valid: list[int] = []
    for g in CANDIDATE_GROUP_SIZES:
        if (
            hidden_size % g == 0
            and moe_intermediate_size % g == 0
            and (hidden_size // g) % 8 == 0
            and (moe_intermediate_size // g) % 8 == 0
        ):
            valid.append(g)
    return valid


def _build_error_message(report: CompatibilityReport) -> str:
    reasons = "\n".join(f"  - {e}" for e in report.errors)
    return (
        f"Model at '{report.model_path}' is not compatible with RoBMQ:\n"
        f"{reasons}"
    )


def _match_adapter(
    keys: list[str],
    preset: dict[str, Any],
) -> tuple[ArchAdapter | None, dict[int, dict[int, set[str]]]]:
    """Try custom preset adapter first, then built-in adapters."""
    adapters: list[ArchAdapter] = []
    if preset.get("expert_weight_template") and preset.get("proj_names"):
        adapters.append(
            ArchAdapter(
                family="custom_preset_moe",
                template=str(preset["expert_weight_template"]),
                proj_names=dict(preset["proj_names"]),
                router_regex=r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)$",
                default_non_convert=("lm_head", "self_attn", "mlp.shared_experts", "mlp.gate"),
            )
        )
    adapters.extend(ARCH_ADAPTERS)

    for adapter in adapters:
        regex = adapter.expert_regex()
        by_layer: dict[int, dict[int, set[str]]] = {}
        for k in keys:
            m = regex.fullmatch(k)
            if not m:
                continue
            layer_id = int(m.group(1))
            expert_id = int(m.group(2))
            proj = m.group(3)
            by_layer.setdefault(layer_id, {}).setdefault(expert_id, set()).add(proj)
        if by_layer:
            return adapter, by_layer
    return None, {}


def _diagnose_unmatched_architecture(keys: list[str], sub_cfg: dict[str, Any]) -> str:
    fused_hit = next((k for k in keys if any(p.search(k) for p in _FUSED_EXPERT_PATTERNS)), None)
    if fused_hit is not None:
        return (
            f"Detected fused/3D expert weight layout (e.g. '{fused_hit}'). "
            "This quantization pipeline requires unfused per-expert 2D gated weights "
            "(gate_proj/up_proj/down_proj or w1/w3/w2)."
        )
    non_gated_hit = next(
        (k for k in keys if any(p.search(k) for p in _NON_GATED_EXPERT_PATTERNS)), None
    )
    if non_gated_hit is not None:
        return (
            f"Detected non-gated 2-projection MoE expert layout (e.g. '{non_gated_hit}'). "
            "Only 3-projection gated MoE experts (SwiGLU/GeGLU/ReGLU) are supported."
        )
    has_any_expert = any(".experts." in k or "moe" in k.lower() for k in keys)
    dense_hit = next((k for k in keys if _DENSE_MLP_PATTERN.search(k)), None)
    if dense_hit is not None and not has_any_expert:
        return (
            f"Detected dense (non-MoE) transformer model (model_type={sub_cfg.get('model_type')!r}, "
            f"e.g. '{dense_hit}'). This package only supports Mixture-of-Experts (MoE) architectures."
        )
    return (
        f"Unrecognized network architecture (model_type={sub_cfg.get('model_type')!r}): "
        "no supported unfused gated MoE expert weight tensors were found in checkpoint keys."
    )


def check_compatibility(
    model_path: Path | str,
    *,
    group_size: int | None = None,
    candidate_bits: tuple[int, ...] | list[int] | None = None,
    model_config: Path | str | None = None,
    raise_on_error: bool = False,
) -> CompatibilityReport:
    """Inspect a checkpoint and verify whether its network structure is supported.

    Reads only ``config.json`` and safetensors JSON metadata headers (zero weight
    loading), making verification instantaneous even for 500 GB+ checkpoints.
    """
    root = Path(model_path).expanduser()
    report = CompatibilityReport(compatible=False, model_path=str(root))

    def fail(check_name: str, reason: str) -> CompatibilityReport:
        report.checks.append(CheckItem(check_name, False, reason))
        report.errors.append(reason)
        if raise_on_error:
            raise UnsupportedModelError(_build_error_message(report), report=report)
        return report

    # 1. Directory & metadata existence
    if not root.is_dir():
        return fail("checkpoint_exists", f"Model directory does not exist: {root}")

    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return fail("checkpoint_exists", f"Missing HuggingFace config.json in {root}")

    try:
        hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return fail("checkpoint_exists", f"Failed to parse config.json: {exc}")

    preset: dict[str, Any] = {}
    if model_config is not None:
        preset = json.loads(Path(model_config).read_text(encoding="utf-8"))

    text_key = preset.get("text_config_key")
    if text_key is None and isinstance(hf_cfg.get("text_config"), dict):
        text_key = "text_config"
    sub_cfg = hf_cfg[text_key] if text_key else hf_cfg

    report.model_type = str(sub_cfg.get("model_type") or hf_cfg.get("model_type") or "unknown")
    archs = hf_cfg.get("architectures") or sub_cfg.get("architectures") or []
    report.architectures = [str(a) for a in archs] if isinstance(archs, list) else [str(archs)]

    index_path = root / INDEX_FILE
    single_path = root / "model.safetensors"
    weight_map: dict[str, str] = {}
    header_cache: dict[str, dict[str, Any]] = {}

    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = dict(index_data["weight_map"])
        except Exception as exc:
            return fail("checkpoint_exists", f"Malformed {INDEX_FILE}: {exc}")
        report.checks.append(
            CheckItem("checkpoint_exists", True, f"Sharded safetensors checkpoint ({len(set(weight_map.values()))} shards)")
        )
    elif single_path.is_file():
        try:
            hdr = _read_safetensors_header(single_path)
        except Exception as exc:
            return fail("checkpoint_exists", f"Malformed model.safetensors: {exc}")
        header_cache["model.safetensors"] = hdr
        weight_map = {k: "model.safetensors" for k in hdr.keys()}
        report.checks.append(
            CheckItem("checkpoint_exists", True, f"Single-file model.safetensors ({len(weight_map)} tensors)")
        )
    else:
        bin_files = list(root.glob("*.bin"))
        hint = " (found legacy PyTorch .bin files; convert to safetensors first)" if bin_files else ""
        return fail("checkpoint_exists", f"No {INDEX_FILE} or model.safetensors found in {root}{hint}")

    keys = list(weight_map.keys())

    # 2. Reject already-quantized checkpoints
    quant_reasons: list[str] = []
    if hf_cfg.get("quantization_config") or sub_cfg.get("quantization_config"):
        qcfg = hf_cfg.get("quantization_config") or sub_cfg.get("quantization_config")
        method = qcfg.get("quant_method", "unknown") if isinstance(qcfg, dict) else str(qcfg)
        quant_reasons.append(f"config.json already specifies quantization_config (quant_method={method!r})")
    for marker in ("native_lowbit.json", "quantize_config.json", "quant_config.json"):
        if (root / marker).is_file():
            quant_reasons.append(f"found quantized checkpoint marker '{marker}'")
    quant_key = next((k for k in keys if _QUANT_TENSOR_PATTERN.search(k)), None)
    if quant_key is not None:
        quant_reasons.append(f"checkpoint contains pre-quantized tensor key '{quant_key}'")
    if quant_reasons:
        return fail(
            "not_already_quantized",
            "Checkpoint is already quantized (" + "; ".join(quant_reasons) + "). "
            "Provide an unquantized BF16/FP16/FP32 source model.",
        )
    report.checks.append(CheckItem("not_already_quantized", True, "No pre-existing quantization metadata or quantized keys"))

    # 3. Match supported unfused gated MoE architecture
    adapter, by_layer = _match_adapter(keys, preset)
    if adapter is None:
        return fail("moe_architecture", _diagnose_unmatched_architecture(keys, sub_cfg))
    report.arch_family = adapter.family
    report.checks.append(
        CheckItem(
            "moe_architecture",
            True,
            f"Matched family '{adapter.family}' (template='{adapter.template}', projs={adapter.proj_names})",
        )
    )

    # 4. Activation function compatibility
    raw_act = str(
        preset.get("activation")
        or _first_present(sub_cfg, "hidden_act", "hidden_activation", "activation_function", default="silu")
    ).lower()
    if raw_act not in ACTIVATION_MAP:
        return fail(
            "activation_supported",
            f"Unsupported MoE activation '{raw_act}'. Supported gated activations: {sorted(ACTIVATION_MAP.keys())}.",
        )
    activation = ACTIVATION_MAP[raw_act]
    report.checks.append(CheckItem("activation_supported", True, f"raw='{raw_act}' -> gated='{activation}'"))

    # 5. Layer topology, expert count, top_k, and completeness
    num_hidden_layers = preset.get("num_hidden_layers") or _first_present(sub_cfg, "num_hidden_layers", "n_layer")
    if num_hidden_layers is None:
        return fail("expert_completeness", "Cannot determine num_hidden_layers from config.json")
    num_hidden_layers = int(num_hidden_layers)

    detected_layers = sorted(by_layer.keys())
    routed_layers = [l for l in detected_layers if l < num_hidden_layers]
    draft_layers = [l for l in detected_layers if l >= num_hidden_layers]
    if not routed_layers:
        return fail("expert_completeness", f"No routed MoE layers found within num_hidden_layers={num_hidden_layers}")

    expert_counts_per_layer = {l: len(by_layer[l]) for l in detected_layers}
    unique_counts = set(expert_counts_per_layer.values())
    if len(unique_counts) != 1:
        return fail(
            "expert_completeness",
            f"Inconsistent expert count across layers: {expert_counts_per_layer}",
        )
    num_experts = next(iter(unique_counts))
    if num_experts < 2:
        return fail(
            "expert_completeness",
            f"Found only {num_experts} expert(s) per layer; MoE quantization requires num_experts >= 2.",
        )

    expected_projs = set(adapter.proj_names.values())
    missing_entries: list[str] = []
    for l in detected_layers:
        if set(by_layer[l].keys()) != set(range(num_experts)):
            missing_entries.append(f"layer {l}: non-contiguous expert IDs (count={len(by_layer[l])})")
            break
        for e in range(num_experts):
            if by_layer[l][e] != expected_projs:
                missing_projs = sorted(expected_projs - by_layer[l][e])
                missing_entries.append(f"layer {l} expert {e}: missing projections {missing_projs}")
                if len(missing_entries) >= 3:
                    break
        if len(missing_entries) >= 3:
            break
    if missing_entries:
        return fail("expert_completeness", "Incomplete expert tensor triplets: " + "; ".join(missing_entries))

    # Check every referenced shard file exists
    missing_shards = sorted(s for s in set(weight_map.values()) if not (root / s).is_file())
    if missing_shards:
        return fail(
            "expert_completeness",
            f"Missing {len(missing_shards)} referenced safetensors shard(s), e.g. {missing_shards[:3]}",
        )

    cfg_experts = _first_present(sub_cfg, "n_routed_experts", "num_local_experts", "num_experts")
    if cfg_experts is not None and int(cfg_experts) != num_experts:
        report.warnings.append(
            f"config.json reports {cfg_experts} experts while weights contain {num_experts}; using actual weight count."
        )

    raw_top_k = preset.get("top_k") or _first_present(
        sub_cfg, "num_experts_per_tok", "top_k", "moe_top_k", "num_selected_experts"
    )
    if raw_top_k is None:
        return fail(
            "expert_completeness",
            "Cannot determine router top_k (num_experts_per_tok / top_k) from config.json.",
        )
    top_k = int(raw_top_k)
    if top_k < 1 or top_k > num_experts:
        return fail("expert_completeness", f"Invalid routing top_k={top_k} for num_experts={num_experts}")

    report.checks.append(
        CheckItem(
            "expert_completeness",
            True,
            f"routed_layers={len(routed_layers)} ({routed_layers[0]}..{routed_layers[-1]}), "
            f"draft_layers={draft_layers}, num_experts={num_experts}, top_k={top_k}, all shards present",
        )
    )

    # 6. Zero-copy safetensors header inspection for dtype & 2D shapes
    def get_tensor_meta(key: str) -> dict[str, Any]:
        shard = weight_map[key]
        if shard not in header_cache:
            header_cache[shard] = _read_safetensors_header(root / shard)
        if key not in header_cache[shard]:
            raise KeyError(f"Key '{key}' listed in index.json but absent from shard '{shard}'")
        return header_cache[shard][key]

    sample_layers = sorted({routed_layers[0], routed_layers[len(routed_layers) // 2], routed_layers[-1], *draft_layers})
    sample_experts = sorted({0, num_experts - 1})
    seen_dtypes: set[str] = set()
    inferred_hidden: int | None = None
    inferred_inter: int | None = None

    try:
        for l in sample_layers:
            for e in sample_experts:
                g_key = adapter.template.format(layer=l, expert=e, proj=adapter.proj_names["gate"])
                u_key = adapter.template.format(layer=l, expert=e, proj=adapter.proj_names["up"])
                d_key = adapter.template.format(layer=l, expert=e, proj=adapter.proj_names["down"])
                g_meta, u_meta, d_meta = get_tensor_meta(g_key), get_tensor_meta(u_key), get_tensor_meta(d_key)

                for k, meta in ((g_key, g_meta), (u_key, u_meta), (d_key, d_meta)):
                    dt = str(meta["dtype"]).upper()
                    seen_dtypes.add(dt)
                    if dt in QUANTIZED_DTYPES or dt not in FLOAT_DTYPES:
                        return fail(
                            "tensor_shapes_and_dtypes",
                            f"Expert tensor '{k}' has unsupported dtype '{dt}'. "
                            f"Expected unquantized floating-point dtype in {sorted(FLOAT_DTYPES)}.",
                        )
                    shape = meta["shape"]
                    if len(shape) != 2:
                        return fail(
                            "tensor_shapes_and_dtypes",
                            f"Expert tensor '{k}' is {len(shape)}D (shape={shape}); expected 2D weight matrix.",
                        )

                g_shape, u_shape, d_shape = g_meta["shape"], u_meta["shape"], d_meta["shape"]
                if g_shape != u_shape or d_shape != [g_shape[1], g_shape[0]]:
                    return fail(
                        "tensor_shapes_and_dtypes",
                        f"Inconsistent gate/up/down shapes at layer {l} expert {e}: "
                        f"gate={g_shape}, up={u_shape}, down={d_shape}",
                    )
                inter_cur, hidden_cur = int(g_shape[0]), int(g_shape[1])
                if inferred_hidden is None:
                    inferred_hidden, inferred_inter = hidden_cur, inter_cur
                elif (hidden_cur, inter_cur) != (inferred_hidden, inferred_inter):
                    return fail(
                        "tensor_shapes_and_dtypes",
                        f"Non-uniform expert dimensions across layers: expected ({inferred_hidden}, {inferred_inter}), "
                        f"got ({hidden_cur}, {inter_cur}) at layer {l} expert {e}",
                    )
    except Exception as exc:
        return fail("tensor_shapes_and_dtypes", f"Failed inspecting safetensors headers: {exc}")

    assert inferred_hidden is not None and inferred_inter is not None
    cfg_hidden = _first_present(sub_cfg, "hidden_size", "d_model")
    if cfg_hidden is not None and int(cfg_hidden) != inferred_hidden:
        return fail(
            "tensor_shapes_and_dtypes",
            f"config.json hidden_size={cfg_hidden} disagrees with tensor shape hidden={inferred_hidden}",
        )

    dtype_str = "/".join(sorted(seen_dtypes))
    report.dtype = dtype_str
    report.checks.append(
        CheckItem(
            "tensor_shapes_and_dtypes",
            True,
            f"Verified float weights ({dtype_str}), 2D shapes gate/up=[{inferred_inter}, {inferred_hidden}], "
            f"down=[{inferred_hidden}, {inferred_inter}]",
        )
    )

    # 7. Packing geometry & group_size feasibility
    valid_groups = _supported_group_sizes(inferred_hidden, inferred_inter)
    report.supported_group_sizes = valid_groups
    if not valid_groups:
        return fail(
            "packing_geometry",
            f"Expert dimensions (hidden={inferred_hidden}, moe_intermediate={inferred_inter}) "
            f"do not satisfy 8-group alignment (width % (8 * group_size) == 0) for any supported "
            f"group_size in {CANDIDATE_GROUP_SIZES}.",
        )

    chosen_group = int(group_size) if group_size is not None else int(preset.get("group_size") or valid_groups[0])
    if chosen_group not in valid_groups:
        return fail(
            "packing_geometry",
            f"Requested group_size={chosen_group} is incompatible with hidden={inferred_hidden}, "
            f"moe_intermediate={inferred_inter} (requires width % (8 * group_size) == 0). "
            f"Supported group_size values for this model: {valid_groups}.",
        )
    report.checks.append(
        CheckItem(
            "packing_geometry",
            True,
            f"group_size={chosen_group} satisfies 8-group packing alignment (supported={valid_groups})",
        )
    )

    # Build verified ModelSpec
    swiglu_limit = preset.get("swiglu_limit")
    if swiglu_limit is None:
        swiglu_limit = _first_present(sub_cfg, "swiglu_limit", default=None)

    dense_layers = [l for l in range(num_hidden_layers) if l not in set(routed_layers)]
    non_convert = list(preset.get("modules_to_not_convert") or adapter.default_non_convert)
    for l in dense_layers:
        marker = f"layers.{l}.mlp"
        if marker not in non_convert:
            non_convert.append(marker)

    scale_dtype = "bfloat16" if "BF16" in seen_dtypes else "float16"
    bits_tuple = tuple(sorted(int(b) for b in (candidate_bits or preset.get("candidate_bits") or (3, 4))))

    spec = ModelSpec(
        name=str(preset.get("name") or sub_cfg.get("model_type") or root.name),
        num_hidden_layers=num_hidden_layers,
        routed_layers=routed_layers,
        draft_layers=draft_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=inferred_hidden,
        moe_intermediate_size=inferred_inter,
        expert_weight_template=adapter.template,
        proj_names=dict(adapter.proj_names),
        activation=activation,
        swiglu_limit=float(swiglu_limit) if swiglu_limit is not None else None,
        group_size=chosen_group,
        candidate_bits=bits_tuple,
        scale_dtype=str(preset.get("scale_dtype") or scale_dtype),
        modules_to_not_convert=non_convert,
        requires_runtime=str(preset.get("requires_runtime") or "native_lowbit_runtime"),
        text_config_key=text_key,
    )

    report.compatible = True
    report.model_spec = spec
    return report


def validate_config_for_model(spec: ModelSpec, config: QuantConfig) -> ModelSpec:
    """Validate user ``QuantConfig`` against a verified ``ModelSpec`` and return updated spec."""
    valid_groups = _supported_group_sizes(spec.hidden_size, spec.moe_intermediate_size)
    if config.group_size not in valid_groups:
        raise ConfigValidationError(
            f"group_size={config.group_size} is incompatible with model '{spec.name}' "
            f"(hidden={spec.hidden_size}, moe_inter={spec.moe_intermediate_size}). "
            f"Supported group_size values: {valid_groups}."
        )

    bits = tuple(sorted(int(b) for b in config.candidate_bits))
    if not bits or any(b not in (2, 3, 4) for b in bits):
        raise ConfigValidationError(
            f"candidate_bits must be a non-empty subset of (2, 3, 4), got {config.candidate_bits}"
        )

    updated = ModelSpec(
        **{
            **spec.to_dict(),
            "group_size": int(config.group_size),
            "candidate_bits": bits,
        }
    )

    min_bpw = updated.bit_cost(min(bits))
    max_bpw = updated.bit_cost(max(bits))
    if config.target_bits < min_bpw - 1e-9 or config.target_bits > max_bpw + 1e-9:
        raise ConfigValidationError(
            f"target_bits={config.target_bits} is outside the feasible physical bit range "
            f"[{min_bpw:.4f}, {max_bpw:.4f}] for candidate_bits={bits} and group_size={updated.group_size}."
        )
    if config.layer_min_bits is not None:
        if config.layer_min_bits > config.target_bits + 1e-9:
            raise ConfigValidationError(
                f"layer_min_bits={config.layer_min_bits} cannot exceed global target_bits={config.target_bits}."
            )
        if config.layer_min_bits < min_bpw - 1e-9 or config.layer_min_bits > max_bpw + 1e-9:
            raise ConfigValidationError(
                f"layer_min_bits={config.layer_min_bits} is outside [{min_bpw:.4f}, {max_bpw:.4f}]."
            )
    if config.cold_min_bits is not None and config.cold_min_bits > max(bits):
        raise ConfigValidationError(
            f"cold_min_bits={config.cold_min_bits} exceeds max(candidate_bits)={max(bits)}."
        )
    return updated
