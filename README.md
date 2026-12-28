# Multiplier-Free BitNet b1.58 Hardware–Algorithm Co-Design (`V8_A4_Group64_DualShift`)

Bit-exact algorithmic modelling, ablation benchmarking, and hardware golden-vector generation for a **100% multiplier-free BitNet b1.58** accelerator architecture validated on Microsoft's official `microsoft/bitnet-b1.58-2B-4T-bf16` checkpoint.

## Key Architectural Findings

1. **Weight-Preserving Group-64 INT4 Microscaling (`W1.58A4-G64`):** Zero-shot Hadamard rotation (`FWHT`) suppresses activation kurtosis (`292.8 -> 8.4`) but collapses WikiText-2 perplexity (`19.89 -> 1918+`) due to re-quantisation of pretrained ternary weights. Group-64 microscaling preserves pretrained weights untouched and cuts intra-group PE accumulator width from **19 bits down to a strict 10-bit mathematical bound (±448)**.
2. **Multiplier-Free 2-Term CSD Dual-Shift Rescaling:** Replaces floating-point output dequantisation with a canonical signed-digit shift-and-add factor (`m * 2^e`, `m in {1.0, 1.125, 1.25, 1.5, 1.75, 1.875, 2.0}`), recovering `+3.07` PPL over 1-term power-of-two scaling (`23.49 -> 20.42`) with only `+0.016` PPL overhead vs. FP32 scaling (`20.41`).
3. **Unstructured Sparsity Clock-Gating vs. Block-Skipping:** Layer-by-layer auditing across all 210 `BitLinear` layers confirms **42.29% natural zero-weight sparsity**, while all-zero `K=16` tiles occur only **1.61%** of the time. Combined with **26.20%** natural INT4 activation zeros, operand isolation + clock gating eliminates **57.41%** of PE additions with zero metadata SRAM overhead.
4. **Bit-Exact `Q11.12` (INT24) Global Accumulation:** Verified on a full `2560 -> 2560` layer with zero overflow (15 peak bits), `MSE = 7.52e-8`, and `MaxAbsErr = 0.00049`.

## WikiText-2 Perplexity & Hardware Ablation Summary

| Configuration | Act Bits | Group Size | Rescaler | WikiText-2 PPL | ΔPPL vs. Base | PE Acc Bits | Joint Zero-Skip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Master Reference | 16 | — | FP16 | `19.906` | `+0.012` | — | 0.0% |
| BitNet `W1.58A8` Baseline | 8 | Per-Token | FP32 | `19.893` | `0.000` | 18-bit | 50.0% |
| Naive `W1.58A4` (No Rotation) | 4 | Per-Token | FP32 | `34.523` | `+14.630` | 14-bit | 64.7% |
| `V1`: `W1.58A8` 1-Term PoT | 8 | Per-Token | `2^e` | `25.377` | `+5.483` | 19-bit | 50.0% |
| `V2`: `W1.58A8` Dual-Shift | 8 | Per-Token | CSD Shift | `20.137` | `+0.243` | 19-bit | 50.1% |
| `V9`: `W1.58A4-G64` 1-Term PoT | 4 | 64 | `2^e` | `23.491` | `+3.598` | 10-bit | 57.4% |
| `V6`: `W1.58A4-G64` FP32 Scale | 4 | 64 | FP32 | `20.408` | `+0.514` | 10-bit | 57.4% |
| **`V8`: Proposed `W1.58A4-G64` Dual-Shift** | **4** | **64** | **CSD Shift (0 Mult)** | **`20.424`** | **`+0.531`** | **10-bit** | **57.4%** |

## Verification Plots

| Perplexity Ablation | Ternary Weight Sparsity Audit |
| :---: | :---: |
| ![Ablation Perplexity](plots/plot1_ablation_perplexity.png) | ![Ternary Sparsity](plots/plot2_ternary_weight_sparsity.png) |

| PE Accumulator Bit-Width Profile | Memory Footprint & Op Reduction |
| :---: | :---: |
| ![PE Bitwidth](plots/plot3_pe_bitwidth_and_scaling.png) | ![Memory and Ops](plots/plot4_memory_and_op_reduction.png) |

## Repository Structure

```text
.
├── notebooks/       # Reproducible Google Colab validation notebook
├── results/         # Raw CSV ablation logs & locked hardware sizing JSON
├── plots/           # 300-DPI verification plots
├── golden_vectors/  # Bit-exact 128b-aligned .hex vectors (32x256 tile) for RTL verification
├── requirements.txt
└── LICENSE
```

## Reproducing in Google Colab

1. Open `notebooks/bitnet_v8_colab_validation.ipynb` in Google Colab with a **T4 GPU (16 GB VRAM)** runtime.
2. Install dependencies (`pip install -r requirements.txt`) and run cells sequentially. Pretrained weights (`microsoft/bitnet-b1.58-2B-4T-bf16`) and WikiText-2 (`Salesforce/wikitext`) are fetched automatically from Hugging Face.

## Acknowledgements

Built upon Microsoft's open-source [BitNet](https://github.com/microsoft/BitNet) (`MIT License`) and `microsoft/bitnet-b1.58-2B-4T-bf16` pretrained weights.
