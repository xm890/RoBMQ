# RoBMQ: Routing-Weighted Budget-Optimal MoE Quantization

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

## Overview

**RoBMQ** (**Ro**uting-Weighted **B**udget-Optimal **M**oE **Q**uantization) is a lightweight, clone-and-run post-training mixed-precision quantization framework for sparse Mixture-of-Experts (MoE) Large Language Models.

Given any local HuggingFace MoE checkpoint, RoBMQ verifies network compatibility via zero-copy header inspection and executes a coupled three-stage pipeline—**multi-domain routing capture (`calib/`)**, **exact physical-budget global ILP bit allocation (`bit_selection/`)**, and **bit-aware AWQ scaling with routing-weighted INT-GPTQ (`quantization/`)**—to export a self-contained, integrity-verified quantized model.

**At a Glance (GLM5.3-Flash, 288-Expert MoE, `group_size=128`):**
- **3.340 physical bits/weight** (`{3, 4}`-bit mix, `118.36 GiB` experts): **79.1% smaller** than BF16 (`567.00 GiB`) and **19.6% smaller** than uniform 4-bit baselines (`4.156 bpw`, `147.29 GiB`).
- **Strong sub-4-bit coding accuracy vs. 4-bit baselines**: Achieves **77.45%** 4-benchmark average—outperforming 4-bit **AWQ** (`76.48%`) and 4-bit **OmniQuant** (`76.51%`), leading all methods on **HumanEval+** (`90.71%`) and **MBPP** (`95.48%`), and staying within `0.38%` of uniform 4-bit **GPTQ** (`77.83%`) at **19.6% lower expert memory**.
- **Minimal dependencies**: Only `torch`, `numpy`, and `safetensors` (zero external MILP solvers; no packaging overhead).

<p align="center">
  <img src="assets/robmq_method.png" alt="RoBMQ: Routing-Weighted Budget-Optimal MoE Quantization" width="100%" />
</p>

---

## 1. Method: Three-Stage Coupled Pipeline

### Stage 1 — Multi-Domain Calibration & Unbiased Routing Capture (`calib/`)
Single-domain calibration induces severe routing bias across specialized MoE experts (code, math, tool-use, multilingual chat, long documents). RoBMQ builds stratified multi-domain corpora ranked by lexical diversity with hash-based evaluation-leakage filtering, then records expert-quota-balanced activations while accumulating exact full-stream squared routing weights:

$$\mathrm{mass}_2(l, e) = \sum_{t \in \mathcal{S}_{l,e}} w_{l,e}(t)^2$$

Tracking full-stream $\mathrm{mass}_2(l, e)$ keeps all downstream error estimates strictly unbiased under bounded per-expert token quotas.

### Stage 2 — Global Physical-Budget ILP Bit Allocation (`bit_selection/`)
For each routed layer $l$, expert $e$, and candidate bit-width $b \in \{3, 4\}$ (or $\{2, 3, 4\}$), RoBMQ measures fast group-wise RTN block-output distortion scaled by $\mathrm{mass}_2(l, e)$ and normalized by per-layer output energy $E_l$:

$$L_{l,e}(b) = \frac{1}{E_l} \cdot \frac{\mathrm{mass}_2(l, e)}{\sum_{t \in \hat{\mathcal{S}}_{l,e}} w_{l,e}(t)^2} \sum_{t \in \hat{\mathcal{S}}_{l,e}} w_{l,e}(t)^2 \left\| E_{l,e}(x_t) - \hat{E}_{l,e}^{(b)}(x_t) \right\|_2^2$$

Bit-widths are then assigned globally by minimizing $\sum_{l,e} L_{l,e}(b_{l,e})$ under the **exact physical storage bit cost** (including 16-bit group scales and $b$-bit zero-points, $c(b) = b + \frac{16 + b}{g}$):

$$\frac{1}{L \cdot E} \sum_{l=1}^{L} \sum_{e=1}^{E} c(b_{l,e}) \le B_{\text{target}}$$

A zero-dependency exact lower-convex-hull MCKP solver enforces global budgets together with optional cold-expert floors (`cold_min_bits`), per-layer floors (`layer_min_bits`), and Expert-Parallel shard byte-balance (`ep_size`, `ep_max_imbalance`).

### Stage 3 — Bit-Aware AWQ Scaling & Routing-Weighted INT-GPTQ (`quantization/`)
1. **Bit-Aware Multi-Domain AWQ Scaling (`scale_search.py`)**: Optimizes layer-shared input (`gate_proj`/`up_proj`) and intermediate (`down_proj`) channel scales directly against the finalized mixed bit-width plan from Stage 2.
2. **Routing-Weighted INT-GPTQ (`gptq.py`)**: Constructs each expert's routing-weighted Hessian $H_{l,e} = X_{l,e}^\top \mathrm{diag}(w_{l,e}^2) X_{l,e} + \lambda I$ and performs block-wise Cholesky error compensation (falling back safely to RTN for ultra-cold experts below `gptq_min_tokens`).
3. **Integrity-Verified Export (`packing.py`, `exporter.py`)**: Packs INT2/INT3/INT4 weights and zero-points into `native_int234_v1` safetensors shards with per-tensor roundtrip checks, atomic file commits, workspace locking, and SHA-256 recipe guards.

---

## 2. Experimental Results (GLM5.3-Flash)

All evaluations below were conducted on **GLM5.3-Flash** (**42 routed MoE layers, 288 experts/layer, top-8 routing, `group_size=128`**) served under identical vLLM TP8 evaluation protocols (`temperature=0`, `seed=0`) and isolated official judges.

All 4-bit baselines (**AWQ**, **GPTQ**, and **OmniQuant** with LET+LWC) use uniform 4-bit weights (`4.156 bpw`, `147.29 GiB` experts), whereas **RoBMQ** operates at `{3, 4}`-bit mixed precision (`3.340 bpw`, `118.36 GiB` experts — **19.6% smaller**):

| Benchmark | Samples | Metric | AWQ | GPTQ | OmniQuant | **RoBMQ** |
|---|---:|---|---:|---:|---:|---:|
| **HumanEval** | 164 | `pass@1` | 96.34% | 96.95% | **97.56%** | 96.95% |
| **HumanEval+** | 140 | `Base / Plus` | 95.00% / 88.57% | 95.00% / 90.00% | 95.00% / 89.29% | **95.00% / 90.71%** |
| **MBPP** | 354 | `pass@1` | 94.35% | 94.07% | 94.35% | **95.48%** |
| **CodeContests** | 165 | `pass@1` | 26.67% | **30.30%** | 24.85% | 26.67% |
| **Average** | — | `Mean` | 76.48% | **77.83%** | 76.51% | 77.45% |

> **Average** is the unweighted mean across `HumanEval`, `HumanEval+` (Plus), `MBPP`, and `CodeContests`. At **19.6% smaller expert storage**, **RoBMQ** surpasses both 4-bit **AWQ** (`+0.97%`) and 4-bit **OmniQuant** (`+0.94%`) overall while achieving the highest `HumanEval+` and `MBPP` scores across all methods.

---

## 3. Quickstart

### Installation

```bash
git clone https://github.com/xm890/RoBMQ.git
cd RoBMQ
pip install -r requirements.txt
# Optional (only needed when running HuggingFace activation capture in Stage 1):
# pip install transformers accelerate
```

### Command-Line Usage (`run.py`)

```bash
# 1. Zero-copy compatibility check (exit 0 = compatible, exit 2 = unsupported)
python run.py check /path/to/bf16-moe-model

# 2. (Optional) Build a multi-domain, leakage-checked calibration corpus
python run.py calib --domains-config domains.json -o /path/to/corpus

# 3. Run the 3-stage pipeline and write the self-contained quantized model
#    (Add --check for a dry-run preflight with zero GPU compute or disk writes)
python run.py quantize /path/to/bf16-moe-model \
  -o /path/to/quantized-model \
  --preset balanced \
  --target-bits 3.34 \
  --candidate-bits 3,4 \
  --calib /path/to/acts_or_corpus
```

### Python Interface (`pipeline.py`)

```python
from pipeline import MoEQuantizer, QuantConfig

# 1. Inspect network topology (raises UnsupportedModelError if incompatible)
quantizer = MoEQuantizer.from_pretrained("/path/to/bf16-moe-model")

# 2. Configure quantization parameters via presets or explicit overrides
config = QuantConfig.from_preset("balanced")  # high_quality | balanced | compact
config.update(target_bits=3.34, candidate_bits=(3, 4), group_size=128, cold_min_bits=3)

# 3. Execute quantization and emit the final model directory
result = quantizer.quantize(
    output_dir="/path/to/quantized-model",
    config=config,
    calibration_data="builtin",  # "builtin" | acts/ dir | corpus dir/JSONL | list[str]
)
print(result.summary())
```

### Built-In Presets

| Preset | `target_bits` | `candidate_bits` | `cold_min_bits` | Recommended Use |
|---|---:|---|---:|---|
| `high_quality` | `3.60` | `(3, 4)` | `3` | Maximum fidelity close to W4, zero 2-bit experts |
| `balanced` | `3.34` | `(3, 4)` | `3` | Default — best Pareto frontier (-19.6% vs. W4, zero coding loss) |
| `compact` | `3.00` | `(2, 3, 4)` | `3` | Tight VRAM budgets requiring sub-3.1b compression |

---

## 4. Compatibility & Repository Layout

`check_compatibility()` inspects only `config.json` and `.safetensors` headers (kilobytes read):

| Criterion | Supported | Fast-Fail Rejection |
|---|---|---|
| Format & Dtype | Sharded / single-file `.safetensors` in `BF16` / `F16` / `F32` | `.bin`-only checkpoints; pre-quantized models (`quantization_config`, `.qweight`, FP8/INT) |
| Architecture | Unfused 2D gated MoE: SwiGLU (`mlp.experts.*.{gate,up,down}_proj`), VLM text-backbone MoE, Mixtral (`w1/w3/w2`) | Dense (non-MoE) LLMs, fused 3D experts (`gate_up_proj`), non-gated 2-proj MoE (`fc1/fc2`) |
| Activation & Shape | `silu/swiglu`, `gelu/geglu`, `relu/reglu`; dimensions divisible by `8 * group_size` | Unsupported nonlinearities, missing projections/shards, or alignment mismatch |

```text
RoBMQ/
├── assets/                 # Method architecture figure (robmq_method.png / .svg)
├── run.py                  # CLI entry point: check | calib | quantize
├── pipeline.py             # Python interface: MoEQuantizer / QuantConfig / quantize_model
├── requirements.txt        # Core dependencies: torch, numpy, safetensors
├── core/                   # Config, zero-copy compatibility gate, checkpoint I/O, engine, logging
├── calib/                  # Stage 1: Multi-domain corpus builder, routing recorder, PyTorch collector
├── bit_selection/          # Stage 2: Fast RTN sensitivity scanner & exact global MCKP/ILP solver
├── quantization/           # Stage 3: Bit-aware AWQ scaling, routing-weighted INT-GPTQ, packed export
└── tests/                  # Compatibility, unit, and end-to-end tests
```

Run the test suite on CPU:
```bash
python -m compileall -q core calib bit_selection quantization tests pipeline.py run.py
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -v
```

---

## Summary & Takeaways

**RoBMQ** demonstrates that coupling **multi-domain unbiased routing statistics**, **exact physical-budget global ILP allocation**, and **bit-aware AWQ + routing-weighted INT-GPTQ** delivers a strong sub-4-bit operating point for sparse MoE deployment:

- **Default `{3, 4}`-bit (`--preset balanced`, `3.340 bpw` on GLM5.3-Flash)**: Cuts expert memory by **19.6%** below uniform 4-bit baselines (**79.1%** below BF16), surpassing 4-bit **AWQ** (`77.45%` vs. `76.48%`) and 4-bit **OmniQuant** (`76.51%`) on average while leading all methods on `HumanEval+` (`90.71%`) and `MBPP` (`95.48%`).
- **Flexible for custom workloads**: Supplying domain-specific calibration data (`--calib`), adjusting `--target-bits`, or adding `--layer-min-bits` / `--ep-size` constraints requires no code modifications.

---

## License

This project is released under the [Apache License 2.0](LICENSE).
