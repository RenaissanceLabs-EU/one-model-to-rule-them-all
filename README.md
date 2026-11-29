---
language:
- multilingual
- en
- sv
license: apache-2.0
tags:
- decision-models
- hierarchical-routing
- meta-router
- omni-modal
- calibration
- huggingface-hub
- renaissance-labs
---

# One Model to Rule Them All (`RenaissanceLabsEU/one-model-router-v1`)

> *"One Ring to rule them all, One Ring to find them,*  
> *One Ring to bring them all, and in the darkness bind them."*  
> — J. R. R. Tolkien, *The Fellowship of the Ring*
>
> *We replace darkness with calibration: **One Model to rule them all, One Tree to find them, One Router to bring them all, and in calibration bind them.***

**Divide-and-Conquer Hierarchical Decision Models to Unify All of Machine Learning.**

This repository contains the trained **4-level Omni-Modal Hierarchical Decision Router** (`one_model_router.pkl`), the **Meta-Decision Hub Router** across all **207,877 decision/classification/ranking models** on Hugging Face, the omni-modal Python SDK & CLI (`one_model_sdk.py`), the full research paper ([`paper/main.tex`](paper/main.tex) and [`paper/one_model_to_rule_them_all.pdf`](paper/one_model_to_rule_them_all.pdf)), and all empirical evaluation artifacts.

- **Try it live (Anything-from-Anything Web App + HF Inference API execution):** [`https://huggingface.co/spaces/RenaissanceLabsEU/one-model-router`](https://huggingface.co/spaces/RenaissanceLabsEU/one-model-router)

![The One Ring of Omni-Modal Routing](paper/figures/fig_lotr_ring_architecture.jpg)

![Cartography of Fine-Grained Any-to-Any Routing](paper/figures/fig_lotr_routing_journey.jpg)

![Logarithmic Routing Scaling and Real 3.28M HF Hub Omni-Modal Taxonomy](paper/figures/fig1_hub_and_scaling.png)

## Headline Results

### 1. Full-Hub Omni-Modal Routing & Meta-Decision Routing (`3,278,257` real Hugging Face models)

Evaluated on **4,214 strictly held-out real Hugging Face models** across 43 task pipelines and 7 omni-modal families (plus **990 held-out decision models** across all 10 decision pipelines):

| Router | Branching Factor | Top-1 Acc | Top-3 Acc | Macro-F1 | ECE-10 ↓ | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Level 0: Omni-Modal Input Router | $b_0 = 7$ | **100.00%** | 100.00% | 1.0000 | **0.0000** | < 0.001 ms |
| Level 2: Domain Router | $b_2 = 7$ | **99.91%** | 100.00% | 0.9990 | **0.0007** | < 0.001 ms |
| Flat 43-way Baseline | 43 | 90.56% | 98.58% | 0.9058 | 0.0085 | 0.001 ms |
| **Hierarchical (L0 → L1, 43 pipelines)** | $7 + b_1 \le 19$ | **90.70%** | **98.67%** | **0.9071** | **0.0105** | **0.004 ms** |
| — w/ Calibrated Abstention ($\tau = 0.70$, 87.8% cov.) | — | **95.89%** | — | — | — | — |
| — w/ Calibrated Abstention ($\tau = 0.95$, 66.3% cov.) | — | **98.85%** | — | — | — | — |
| **Meta-Decision Hub Router (207,877 models)** | 10 | **96.16%** | **99.49%** | **0.9618** | **0.0134** | **0.002 ms** |

![Held-Out Hub Routing Accuracy and Calibrated Abstention](paper/figures/fig2_hub_routing_eval.png)

![The 207,877 Decision Models on Hugging Face](paper/figures/fig3_decision_hub_taxonomy.png)

### 2. End-to-End Leaf Specialist Routing Proof (Frozen Swedish Holdout, $n=532$, 22 Agencies)

Evaluating leaf-level hierarchical routing across three heterogeneous trained specialists ([`swedish-decision-saga-v1`](https://huggingface.co/RenaissanceLabsEU/swedish-decision-saga-v1), [`swedish-decision-qwen3-1.7b-mlx`](https://huggingface.co/RenaissanceLabsEU/swedish-decision-qwen3-1.7b-mlx), [`swedish-decision-gemma4-e4b-mlx`](https://huggingface.co/RenaissanceLabsEU/swedish-decision-gemma4-e4b-mlx)):

| System (`swedish-decision-dataset-v1`, n=532 frozen) | Accuracy | Macro-F1 | NLL ↓ | Brier ↓ | ECE-10 ↓ | Selective Acc (`conf ≥ 0.90`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-1.7B` Zero-Shot (cal.) | 34.0% | 0.154 | 1.356 | 0.712 | 0.184 | — |
| `swedish-decision-qwen3-1.7b-mlx` | 53.8% | 0.206 | 1.116 | 0.587 | 0.080 | — |
| `swedish-decision-saga-v1` | 56.0% | 0.330 | 1.168 | 0.596 | 0.168 | 77.7% (22.7% cov.) |
| `swedish-decision-gemma4-e4b-mlx` | 63.7% | 0.348 | 0.931 | 0.488 | 0.065 | 89.7% (12.8% cov.) |
| **3-Specialist Hierarchical Decision Router** | **69.5%** (`+5.8pp`, CI `[+2.7%, +14.9%]`) | **0.383** | **0.861** | **0.442** | **0.057** | **95.5%** (12.6% cov.) |

![End-to-End Frozen Specialist Routing Proof](paper/figures/fig4_frozen_specialist_proof.png)

## Quick Start

```bash
# Route a Swedish decision task across all 207,877 decision models on Hugging Face
python3 one_model_sdk.py \
  "Swedish public administration decision classification for CSN student aid" \
  --modalities text --language sv --decision-only --permissive-only --top-k 5

# Route an audio transcription task across the full 3.28M-model Hub
python3 one_model_sdk.py \
  "Transcribe Swedish speech audio recording to text whisper" \
  --modalities audio --language sv --top-k 5
```

## Citation

```bibtex
@techreport{moell2026onemodel,
  title={One Model to Rule Them All: Divide-and-Conquer Hierarchical Decision Models to Unify All of Machine Learning},
  author={Mo{\"e}ll, Birger},
  institution={Renaissance Labs},
  year={2026},
  url={https://huggingface.co/RenaissanceLabsEU/one-model-router-v1}
}
```
