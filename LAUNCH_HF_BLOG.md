# One Model to Rule Them All: Routing Across 3.28 Million Hugging Face Models in 0.5 Milliseconds

The Hugging Face Hub now hosts **3,278,257 open models** spanning text, vision, audio, video, 3D, tabular forecasting, and robotics — including **207,877 decision/classification/ranking models** alone. Yet almost everyone still interacts with machine learning through a single monolithic LLM, hoping one general model is good enough at every modality, language, and domain.

We asked a simpler question: **what if one small, calibrated, divide-and-conquer router unified the entire Hugging Face Hub?**

- **Interactive Demo & Project Page:** https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/
- **Paper (11-page PDF):** https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/one_model_to_rule_them_all.pdf
- **Model & Code:** https://huggingface.co/RenaissanceLabsEU/one-model-router-v1 · https://github.com/RenaissanceLabs-EU/one-model-to-rule-them-all
- **Live HF Space:** https://huggingface.co/spaces/RenaissanceLabsEU/one-model-router

---

## Why Flat Routing Breaks at Hub Scale

Routing a user request directly over `N = 3.28M` models with flat dense retrieval costs `O(N)` compute and gigabytes of RAM. In our empirical scaling experiment on the real 3.28M Hub snapshot (`minishlab/potion-multilingual-128M`, 256-dim embeddings), flat dense search stays fast below ~30k models, then scales linearly to **83.3 ms (`p99 = 133.7 ms`) and 3.20 GB FP32 RAM** (800 MB int8).

Instead, we decompose routing into a **4-level calibrated decision hierarchy**:

1. **Level 0 — Omni-Modal Gate (`b₀ = 7`):** Routes incoming modality tokens (`text`, `vision`, `audio`, `multimodal`, `video`, `rl_robotics`, `tabular_timeseries`) and enforces I/O type signatures (`m_in → m_out`).
2. **Level 1 — Pipeline Router (`43` HF pipelines):** Selects the exact task pipeline inside the chosen modality.
3. **Level 2 — Domain & Style Router:** Narrows by domain, language, and aesthetic/niche tags (e.g. `manga/anime` vs `photorealism`, `Swedish ASR` vs `English ASR`).
4. **Level 3 — B-Tree Indexed Leaf Store:** Resolves concrete specialist models via a composite `(pipeline_tag, downloads DESC)` B-tree index in **`O(log N)`** time.

At **3,278,257 models**, this keeps median routing latency flat at **0.52 ms** (`p99 = 1.13 ms`) and memory constant at **13.6 MB** — **159.8× faster and 235.6× smaller RAM** than flat dense search.

*(One practical lesson we hit while benchmarking: without a composite `(pipeline_tag, downloads DESC)` index on the leaf store, SQLite sorts up to 708k rows per query and slows to 115.8 ms at 3.28M. `O(log N)` routing requires both hierarchical branching and pre-indexed leaf buckets.)*

---

## Key Experimental Results

### 1. Hybrid Hierarchy + Dense Dominates Every Baseline
On **1,549 held-out Hub models** across 43 pipelines:
- **Hybrid (4-Level Hierarchy + In-Modality Dense):** **94.96% Top-1 / 99.55% Top-3** (`0.9504` Macro-F1) at **0.46 ms** — beating pure TF-IDF (`85.54%`), 3.2 GB Flat Dense 1-NN (`92.64%`, `83.3 ms`), and zero-shot `Qwen3-0.6B` LLM-as-Router (`19.8%`, `168.2 ms`).

On **160 messy real-world user queries** (80 fine-grained niches, 40 implicit/noisy prompts naming no pipeline, 40 multilingual prompts in Swedish, German, French, Spanish, and Japanese):
- Pure English TF-IDF drops to **57.5%** (`47.5%` multilingual).
- Zero-shot `Qwen3-0.6B` gets **61.9%** at **147.3 ms**.
- Swapping the node encoder to `paraphrase-multilingual-MiniLM-L12-v2` inside our type-safe Gate-0 hierarchy jumps to **91.87% Top-1 / 98.75% Top-3** (**97.5%** multilingual, **85.0%** implicit) at **9.26 ms** — **16× faster and +30.0 pp more accurate** than `Qwen3-0.6B`.

### 2. 220-Task Stress Test: Omni-Modal Disambiguation & OOD Abstention
- **Omni-modal disambiguation (`n = 30`):** When given identical ambiguous text (`"Analyze this"`) paired with audio, image, or tabular inputs, explicit modality tokens achieve **100.0%** Level-0 routing vs **0.0%** text-only.
- **OOD / impossible requests (`n = 30`, e.g. booking flights or gibberish):** Max pipeline cosine similarity separates in-distribution ML tasks from out-of-distribution requests with **0.9590 AUROC** (`90.0%` OOD rejection at `cos < 0.35`).
- **Selective accuracy:** **97.6%** at confidence `≥ 0.50` (`78.1%` coverage) and **100.0%** at `≥ 0.70`.

### 3. Live End-to-End Execution Beats a Monolithic Generalist
On **80 real verifiable tasks** executed live on Apple Silicon (M5) across `text-ranking`, 5-language `sentence-similarity`, domain `zero-shot-classification`, and math/code `text-generation`:
- **Monolithic Generalist (`Qwen3-0.6B`, 596M):** `67.5%` accuracy, `225.7 ms/task`
- **Routed Specialist (`One-Model Hybrid Router → Top-1 Specialist`):** **`85.0%` accuracy (+17.5 pp)**, **`0.0%` routing regret** vs the oracle, **`155.5 ms/task` (1.45× faster, incl. routing)**, and **`244.6M` mean active params (2.44× fewer)**

### 4. Dynamic Hub Evolution Without Retraining
On a chronological split at `2026-09-13` (`3,010` unseen future Hub models), the untouched hierarchy generalizes at **85.48% Top-3** with zero retraining, and inserting **1,000 newly released models** into the B-tree leaf store takes **7.22 ms** (**6,557× faster** than a 47.3 s full retrain).

---

## Honest Limits
- **Untagged Hub long tail:** 64.9% of Hub models (2.13M / 3.28M) lack a `pipeline_tag`; leaf retrieval currently indexes the 1.15M tagged models.
- **Typed modality envelope vs raw neural encoder:** Level 0 currently consumes modality type tokens rather than raw pixels/waveforms directly.
- **Remote leaf loading cost:** Routing takes `<10 ms`, whereas cold-starting arbitrary remote Hub models still depends on provider/inference infrastructure.

Try the live Anything-from-Anything router on the [project page](https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/) or reproduce all 5 experiments from the [GitHub repo](https://github.com/RenaissanceLabs-EU/one-model-to-rule-them-all) (MIT licensed).
