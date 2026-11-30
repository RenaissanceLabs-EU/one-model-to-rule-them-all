# Launch Kit — One Model to Rule Them All

## 1. arXiv Submission Metadata
- **Title:** One Model to Rule Them All: Divide-and-Conquer Hierarchical Decision Models to Unify All of Machine Learning
- **Authors:** Birger Moëll (Renaissance Labs)
- **Primary category:** `cs.LG` (Machine Learning)
- **Cross-list:** `cs.AI` (Artificial Intelligence), `cs.IR` (Information Retrieval)
- **Source tarball (verified clean pdflatex build):** `arxiv_one_model_to_rule_them_all.tar.gz`
- **Comments field:** `11 pages, 10 figures. Code, interactive demo, and 3.28M HF Hub routing experiments: https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/`
- **Abstract:** Copy verbatim from `paper/main.tex` (and optionally add the 1-sentence summary of Exps 1–5).

---

## 2. Show HN
**Title:**
> Show HN: One Model to Rule Them All – Routing across 3.28M Hugging Face models in 0.5ms

**URL:**
> https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/

**First comment (author context):**
> Hi HN! There are now 3.28M open models on Hugging Face across text, vision, audio, video, 3D, and tabular tasks, yet most people still throw every prompt at one monolithic LLM.
>
> We built a 4-level divide-and-conquer hierarchical router (`Modality → Pipeline → Domain/Style → B-Tree Indexed Leaf`) over the full 3.28M HF Hub snapshot (including a dedicated Meta-Decision router over 207k classification/ranking models) plus an interactive Anything-from-Anything demo on the page above.
>
> A few concrete numbers from our 5 experiments (all reproducible from the repo):
> - **Scaling (10² → 3.28M models):** Flat dense scan (`potion-multilingual-128M`, 256-d) scales linearly to 83.3 ms and 3.2 GB FP32 RAM. Our 4-level hierarchy + composite B-tree leaf index stays flat at **0.52 ms** and **13.6 MB RAM** (160× faster, 236× less RAM).
> - **Baselines:** Hybrid hierarchical + in-modality dense hits **94.96% Top-1 / 99.55% Top-3** at 0.46 ms on 43 Hub pipelines. On 160 messy/multilingual user queries (sv/de/fr/es/ja), swapping in `paraphrase-multilingual-MiniLM-L12-v2` inside our type-safe Gate-0 hierarchy hits **91.9% Top-1** at 9.3 ms vs 61.9% at 147 ms for zero-shot `Qwen3-0.6B`.
> - **Live end-to-end execution (80 verifiable tasks on Apple M5):** Routing to lightweight specialists beats a monolithic `Qwen3-0.6B` generalist by **+17.5 pp** (85.0% vs 67.5%, 0.0% routing regret) while running 1.45× faster with 2.44× fewer active params.
> - **Dynamic Hub growth:** Zero-retrain leaf insertion indexes 1,000 newly released models in **7.2 ms** (6,557× faster than retraining).
>
> Honest limits are in Section 7 of the paper (64.9% of Hub models still lack a `pipeline_tag`, and Level 0 uses typed modality tokens rather than raw pixels/waveforms). Happy to answer questions or take critique!

---

## 3. X / Twitter Thread (3 posts)
**Post 1:**
> There are 3,278,257 open models on @huggingface — yet almost everyone still throws every task at one giant LLM.
>
> We built **One Model to Rule Them All**: a 4-level divide-and-conquer hierarchical router over the entire 3.28M HF Hub.
>
> • 0.52 ms latency & 13.6 MB RAM at 3.28M models (160× faster, 236× smaller than flat dense search)
> • 95.0% Top-1 / 99.6% Top-3 across 43 Hub pipelines
> • +17.5 pp higher accuracy than a monolithic generalist in live end-to-end execution (0% routing regret, 2.4× fewer active params)
>
> Interactive demo + 11-page paper (with Tolkien cartography maps):
> https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/

**Post 2:**
> One honest finding we loved: pure English TF-IDF collapses to 57.5% on messy/multilingual human prompts (47.5% across sv/de/fr/es/ja).
>
> Swapping the node encoder to `paraphrase-multilingual-MiniLM-L12-v2` inside our type-safe Gate-0 hierarchy jumps to **91.9% Top-1** (**97.5%** multilingual) in 9.3 ms — **16× faster and +30 pp more accurate** than zero-shot Qwen3-0.6B LLM-as-router.
>
> OOD/impossible prompts ("book me a flight") are rejected at **0.959 AUROC**.

**Post 3:**
> Everything is MIT licensed and reproducible on a single laptop:
> - Project page & live router: https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/
> - HF model: https://huggingface.co/RenaissanceLabsEU/one-model-router-v1
> - Code & all 5 experiment scripts: https://github.com/RenaissanceLabs-EU/one-model-to-rule-them-all

---

## 4. LinkedIn Post
> **One Model to Rule Them All: Can a 13.6 MB hierarchical router unify all 3.28 million models on Hugging Face?**
>
> Most AI systems still treat a single monolithic LLM as the answer to every problem — text, vision, audio, ranking, classification, forecasting. Meanwhile, the open-source ecosystem on Hugging Face now has **3.28 million models**, including **207,877 specialized decision, classification, and ranking models**.
>
> We just released our paper, code, and interactive demo exploring divide-and-conquer hierarchical routing (`Modality → Pipeline → Domain/Style → B-Tree Indexed Leaf`):
> - **160× faster & 236× less RAM** than flat dense retrieval at 3.28M models (`0.52 ms`, `13.6 MB` vs `83.3 ms`, `3.2 GB`)
> - **94.96% Top-1 / 99.55% Top-3** across 43 Hub pipelines with hybrid hierarchical + in-modality dense fusion
> - **+17.5 pp higher downstream accuracy** (85.0% vs 67.5%, 0.0% routing regret) than a monolithic generalist in live end-to-end execution across ranking, 5-language similarity, zero-shot classification, and math/code, using **2.44× fewer active parameters**
> - **Zero-retrain catalog updates:** 1,000 new Hub models indexed in `7.2 ms` (`6,557×` faster than retraining)
>
> Try the live Anything-from-Anything router and read the full 11-page paper here:
> https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/
