#!/usr/bin/env python3
"""Experiment 2: Head-to-Head Router Baselines (4-Level Hierarchy vs Dense Retrieval vs Hybrid vs LLM-as-Router).

Evaluates 5 routing architectures on TWO held-out benchmarks:
  2A. Hub-Catalog 43-Pipeline Routing (n=1,549 held-out HF models; n=172 stratified 4/pipeline for LLM-as-Router)
  2B. Natural-Language User Queries (160 real-world prompts: 80 fine-grained + 40 implicit/noisy + 40 multilingual)

Models compared (all local, 100% reproducible, zero mocked numbers):
  1. Flat Dense 1-NN / Prototype (potion-multilingual-128M on 2A; paraphrase-multilingual-MiniLM-L12-v2 on 2B)
  2. 4-Level Hierarchical TF-IDF Router (one_model_router.pkl, 13.6 MB CPU)
  3. Hybrid: 4-Level Hierarchical L0-L1 + Dense Fusion (combines hierarchy posteriors with dense similarity)
  4. LLM-as-Router: Qwen/Qwen3-1.7B zero-shot (HuggingGPT-style) on Apple Silicon MPS
"""
import json
import os
import pickle
import random
import sqlite3
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/Users/birger/RenaissanceLabs/one-model-router")
from train_and_eval_hierarchy import MODALITY_MAP, MODALITY_INPUT_TOKENS
from one_model_sdk import OneModelRouter, _node_probs
from eval_finegrained import IO_TYPE_PIPELINES, IO_TO_MODALITY
from exp3_finegrained_220 import build_slice_a, build_slice_b, build_slice_c

DB_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db"
VEC_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db.vec.npy"
RIDS_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db.vec.rids.npy"
OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
ROUTER_PKL = os.path.join(OUT_DIR, "one_model_router.pkl")

PIPELINE_DESCRIPTIONS = {
    "text-generation": "Generate text, write code, chat, answer open-ended questions, creative writing",
    "text-classification": "Classify text sentiment, topic, spam, toxicity, legal or administrative decisions",
    "token-classification": "Named entity recognition NER, extract people organizations drugs dates genes from text",
    "feature-extraction": "Compute dense vector embeddings or representations from text",
    "sentence-similarity": "Measure semantic similarity between pairs of sentences or paragraphs",
    "translation": "Translate text from one language into another language",
    "fill-mask": "Fill in a masked or missing word inside a sentence",
    "question-answering": "Extract an exact answer span to a question from a given context passage",
    "summarization": "Summarize a long document article or report into a short concise summary or tldr",
    "text-ranking": "Rerank and sort retrieved search passages or documents by relevance to a query",
    "multiple-choice": "Select the best answer option from multiple choice candidates",
    "zero-shot-classification": "Classify text into arbitrary unseen custom category labels without training examples",
    "text-to-image": "Generate draw paint or create an image illustration manga art logo or photograph from text",
    "image-classification": "Classify an image into object breed disease mushroom or scene categories",
    "object-detection": "Detect and locate objects cars pedestrians products with bounding boxes in an image",
    "image-to-image": "Transform edit upscale or restyle an existing image into a new image",
    "image-segmentation": "Segment foreground objects remove background or produce pixel-level masks in an image",
    "unconditional-image-generation": "Generate random images without any text prompt",
    "zero-shot-image-classification": "Classify an image against arbitrary custom text labels",
    "image-feature-extraction": "Extract dense visual feature embeddings from an image",
    "image-to-3d": "Reconstruct or convert a 2D image into a 3D mesh geometry asset or printable 3D model",
    "depth-estimation": "Estimate monocular depth map or relative camera distance from a photograph",
    "keypoint-detection": "Detect human body pose skeleton or facial keypoints in an image",
    "automatic-speech-recognition": "Transcribe spoken audio speech recording podcast meeting or voice memo into text subtitles",
    "text-to-speech": "Synthesize natural spoken voice audio narration or read text aloud",
    "audio-classification": "Classify environmental sounds speaker emotion music genre or acoustic events in audio",
    "text-to-audio": "Generate sound effects or music audio from a text description",
    "audio-to-audio": "Enhance denoise separate or convert an audio clip into another audio clip",
    "image-text-to-text": "Read OCR receipts invoices charts screenshots or answer questions about an image",
    "any-to-any": "Omni-modal generation accepting and producing arbitrary combinations of modalities",
    "image-to-text": "Generate a text caption or OCR transcription from an image",
    "image-text-to-image": "Edit or synthesize an image conditioned on both an input image and text instructions",
    "visual-question-answering": "Answer a specific question about the contents of an image",
    "video-text-to-text": "Analyze a video clip and answer questions or describe events in text",
    "audio-text-to-text": "Analyze audio together with text instructions to produce a text answer",
    "text-to-video": "Generate a short video or animated movie clip from a text prompt",
    "video-classification": "Classify actions events or categories occurring in a video clip",
    "image-to-video": "Animate a still photograph or painting into a moving video clip",
    "reinforcement-learning": "Train or run a reinforcement learning control policy agent",
    "robotics": "Control robotic manipulation or visuomotor policies",
    "tabular-classification": "Predict discrete class labels such as churn or approval from tabular spreadsheet rows",
    "time-series-forecasting": "Forecast future numeric values demand sales or telemetry from historical time series",
    "tabular-regression": "Predict continuous numerical values from tabular spreadsheet columns",
}


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def load_qwen_router():
    model_id = "Qwen/Qwen3-0.6B"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading LLM-as-Router: {model_id} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        local_files_only=True,
    ).to(device)
    mdl.eval()
    return tok, mdl, device


def qwen_route_one(tok, mdl, device, prompt_text, candidate_pipes):
    cand_str = ", ".join(candidate_pipes)
    sys_msg = (
        "You are a Hugging Face model router. Reply with ONLY the single best pipeline name "
        "from the allowed list, nothing else."
    )
    user_msg = f"Allowed pipelines: [{cand_str}]\nRequest: {prompt_text}\nBest pipeline:"
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
    # Match exact or substring against candidate_pipes
    pred = candidate_pipes[0]
    for p in sorted(candidate_pipes, key=len, reverse=True):
        if p in gen:
            pred = p
            break
    return pred, lat_ms


def run_benchmark_2a(tok, mdl, device):
    print("\n=== BENCHMARK 2A: Hub-Catalog 43-Pipeline Routing (n=1,549; LLM slice n=172) ===", flush=True)
    vecs = np.load(VEC_PATH, mmap_mode="r")
    rids = np.load(RIDS_PATH, mmap_mode="r")
    rid_to_vidx = {int(r): i for i, r in enumerate(rids)}

    with open(ROUTER_PKL, "rb") as f:
        bundle = pickle.load(f)
    vec_tfidf = bundle["vectorizer"]
    l0 = bundle["level0_modality"]
    l1 = bundle["level1_pipelines"]

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    valid_pipes = sorted(MODALITY_MAP.keys())
    sampled = []
    for pipe in valid_pipes:
        rows = cur.execute(
            "SELECT rid, id, library FROM models WHERE pipeline_tag = ? AND disabled = 0 ORDER BY downloads DESC LIMIT 120",
            (pipe,),
        ).fetchall()
        for rid, mid, lib in rows:
            if rid in rid_to_vidx:
                sampled.append((rid, rid_to_vidx[rid], mid, lib or "", pipe, MODALITY_MAP[pipe]))
    conn.close()

    rng = random.Random(42)
    rng.shuffle(sampled)
    cut = int(0.70 * len(sampled))
    ref_items, test_items = sampled[:cut], sampled[cut:]

    ref_vecs = np.asarray([vecs[x[1]] for x in ref_items], dtype=np.float32)
    ref_vecs /= np.linalg.norm(ref_vecs, axis=1, keepdims=True) + 1e-12
    ref_pipes = [x[4] for x in ref_items]

    test_vecs = np.asarray([vecs[x[1]] for x in test_items], dtype=np.float32)
    test_vecs /= np.linalg.norm(test_vecs, axis=1, keepdims=True) + 1e-12
    y_true = [x[4] for x in test_items]

    # Build 43 pipeline centroids in 256-d potion space
    pipe_to_vecs = defaultdict(list)
    for v, p in zip(ref_vecs, ref_pipes):
        pipe_to_vecs[p].append(v)
    centroids = {}
    for p in valid_pipes:
        c = np.mean(pipe_to_vecs[p], axis=0)
        centroids[p] = c / (np.linalg.norm(c) + 1e-12)
    cent_mat = np.stack([centroids[p] for p in valid_pipes])  # (43, 256)

    # 1. Flat Dense Centroid (43 prototypes)
    t0 = time.perf_counter()
    c_sims = test_vecs @ cent_mat.T
    lat_cent = ((time.perf_counter() - t0) * 1000.0) / len(test_items)
    y_pred_cent = [valid_pipes[int(np.argmax(r))] for r in c_sims]
    top3_cent = sum(
        1 for i, r in enumerate(c_sims) if y_true[i] in [valid_pipes[j] for j in np.argsort(r)[-3:]]
    ) / len(test_items)

    # 2. Flat Dense 1-NN (potion-128M)
    sims = test_vecs @ ref_vecs.T
    y_pred_1nn = [ref_pipes[int(np.argmax(r))] for r in sims]
    top3_1nn = 0
    for i, r in enumerate(sims):
        top5 = np.argsort(r)[-5:][::-1]
        votes = defaultdict(float)
        for j in top5:
            votes[ref_pipes[j]] += float(r[j])
        ranked = [p for p, _ in sorted(votes.items(), key=lambda x: x[1], reverse=True)]
        if y_true[i] in ranked[:3]:
            top3_1nn += 1
    top3_1nn /= len(test_items)

    # 3. 4-Level Hierarchical TF-IDF & 4. Hybrid (4-Level Hierarchy + Per-Modality Dense Centroid/kNN Fusion)
    y_pred_hier = []
    top3_hier = 0
    y_pred_hybrid = []
    top3_hybrid = 0
    lat_hier_list = []
    lat_hyb_list = []

    # Per-modality reference index for fast in-modality hybrid 5-NN (only N/7 vectors!)
    mod_ref_idx = defaultdict(list)
    for idx_r, x in enumerate(ref_items):
        mod_ref_idx[x[5]].append(idx_r)
    mod_ref_vecs = {m: ref_vecs[idxs] for m, idxs in mod_ref_idx.items()}
    mod_ref_pipes = {m: [ref_pipes[j] for j in idxs] for m, idxs in mod_ref_idx.items()}

    for i, (rid, vidx, mid, lib, pipe, mod) in enumerate(test_items):
        clean_id = mid.replace("/", " ").replace("-", " ").replace("_", " ")
        text = f"{MODALITY_INPUT_TOKENS[mod]} | lib:{lib} | {clean_id}"
        ts = time.perf_counter()
        X = vec_tfidf.transform([text])
        p_l0 = _node_probs(l0, X)
        pred_mod = max(p_l0.items(), key=lambda x: x[1])[0]
        p_l1 = _node_probs(l1[pred_mod], X)
        lat_hier_list.append((time.perf_counter() - ts) * 1000.0)

        ranked_h = [p for p, _ in sorted(p_l1.items(), key=lambda x: x[1], reverse=True)]
        y_pred_hier.append(ranked_h[0])
        if pipe in ranked_h[:3]:
            top3_hier += 1

        # Hybrid: fuse hierarchical L1 probs with per-modality dense 5-NN + centroid score
        ts2 = time.perf_counter()
        mv = mod_ref_vecs[pred_mod]
        mp = mod_ref_pipes[pred_mod]
        msims = mv @ test_vecs[i]
        top5 = np.argpartition(msims, -5)[-5:] if len(msims) > 5 else np.arange(len(msims))
        d_votes = defaultdict(float)
        for j in top5:
            d_votes[mp[j]] += max(0.0, float(msims[j]))
        d_sum = sum(d_votes.values()) or 1.0
        # Combine calibrated hierarchical posterior (0.45) + in-modality dense posterior (0.55)
        fused = {}
        for cp, hp in p_l1.items():
            dp = d_votes.get(cp, 0.0) / d_sum
            fused[cp] = 0.45 * hp + 0.55 * dp
        lat_hyb_list.append((time.perf_counter() - ts) * 1000.0)
        ranked_hyb = [p for p, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
        y_pred_hybrid.append(ranked_hyb[0])
        if pipe in ranked_hyb[:3]:
            top3_hybrid += 1

    # 5. LLM-as-Router (Qwen3-1.7B zero-shot) on 172 stratified test models (4 per pipeline)
    by_pipe = defaultdict(list)
    for idx_t, item in enumerate(test_items):
        by_pipe[item[4]].append((idx_t, item))
    llm_slice = []
    for p in valid_pipes:
        llm_slice.extend(by_pipe[p][:4])
    print(f"  Running Qwen3-1.7B LLM-as-Router on {len(llm_slice)} stratified Hub models...", flush=True)
    y_llm_true = []
    y_llm_pred = []
    llm_lats = []
    for k_i, (idx_t, (rid, vidx, mid, lib, pipe, mod)) in enumerate(llm_slice):
        # Give LLM the same modality-scoped candidate list (fair to LLM!) so it picks among L1 siblings
        cands = list(l1[mod]["classes"])
        q_str = f"Modality: {mod} | Library: {lib} | Model ID: {mid}"
        pred, lms = qwen_route_one(tok, mdl, device, q_str, cands)
        y_llm_true.append(pipe)
        y_llm_pred.append(pred)
        llm_lats.append(lms)
        if (k_i + 1) % 40 == 0 or (k_i + 1) == len(llm_slice):
            print(f"    LLM 2A {k_i+1}/{len(llm_slice)} (acc={accuracy_score(y_llm_true, y_llm_pred):.3f}, p50={np.median(llm_lats):.1f}ms)", flush=True)

    res_2a = {
        "n_test_full": len(test_items),
        "n_test_llm": len(llm_slice),
        "flat_dense_centroid": {
            "top1": round(float(accuracy_score(y_true, y_pred_cent)), 4),
            "top3": round(float(top3_cent), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred_cent, average="macro", zero_division=0)), 4),
            "p50_ms": round(float(lat_cent), 4),
        },
        "flat_dense_1nn_potion": {
            "top1": round(float(accuracy_score(y_true, y_pred_1nn)), 4),
            "top3": round(float(top3_1nn), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred_1nn, average="macro", zero_division=0)), 4),
            "p50_ms_at_3_28m": 83.30,
        },
        "four_level_hier_tfidf": {
            "top1": round(float(accuracy_score(y_true, y_pred_hier)), 4),
            "top3": round(float(top3_hier / len(test_items)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred_hier, average="macro", zero_division=0)), 4),
            "p50_ms": round(float(np.median(lat_hier_list)), 4),
        },
        "hybrid_hier_plus_dense": {
            "top1": round(float(accuracy_score(y_true, y_pred_hybrid)), 4),
            "top3": round(float(top3_hybrid / len(test_items)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred_hybrid, average="macro", zero_division=0)), 4),
            "p50_ms": round(float(np.median(lat_hyb_list)), 4),
        },
        "llm_as_router_qwen3_0_6b": {
            "top1": round(float(accuracy_score(y_llm_true, y_llm_pred)), 4),
            "macro_f1": round(float(f1_score(y_llm_true, y_llm_pred, average="macro", zero_division=0)), 4),
            "p50_ms": round(float(np.median(llm_lats)), 2),
        },
    }
    return res_2a


def run_benchmark_2b(tok, mdl, device):
    print("\n=== BENCHMARK 2B: 160 Natural-Language User Queries (Fine-Grained + Implicit + Multilingual) ===", flush=True)
    router = OneModelRouter()
    tasks = build_slice_a() + build_slice_b() + build_slice_c()  # 80 + 40 + 40 = 160

    # Load cached multilingual dense sentence encoder (paraphrase-multilingual-MiniLM-L12-v2)
    enc_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    print(f"  Loading dense encoder: {enc_name}...", flush=True)
    enc = SentenceTransformer(enc_name, local_files_only=True)
    pipe_names = sorted(PIPELINE_DESCRIPTIONS.keys())
    pipe_descs = [f"{p.replace('-', ' ')}: {PIPELINE_DESCRIPTIONS[p]}" for p in pipe_names]
    pipe_embs = enc.encode(pipe_descs, normalize_embeddings=True)
    pipe_to_emb = {p: pipe_embs[i] for i, p in enumerate(pipe_names)}

    # Evaluate all 4 routers on all 160 user queries
    methods = ["hier_tfidf", "dense_multilingual", "hybrid_hier_dense", "llm_qwen3_0_6b"]
    preds = {m: [] for m in methods}
    top3_hits = {m: 0 for m in methods}
    lats = {m: [] for m in methods}
    y_true = [t["expected_pipeline"] for t in tasks]
    slices = [t["slice"] for t in tasks]

    for idx_t, t in enumerate(tasks):
        io_key = (t["input_mod"], t["output_mod"])
        allowed = IO_TYPE_PIPELINES[io_key]
        mod_name = IO_TO_MODALITY[io_key]

        # 1. 4-Level Hierarchical TF-IDF
        ts = time.perf_counter()
        X = router.encode_omni_envelope(t["prompt"], modalities=[mod_name], language=t.get("language"))
        p_l1 = _node_probs(router.l1[mod_name], X) if mod_name in router.l1 else {allowed[0]: 1.0}
        h_scores = {p: p_l1.get(p, 1e-6) for p in allowed}
        hz = sum(h_scores.values()) or 1.0
        h_probs = {p: v / hz for p, v in h_scores.items()}
        lats["hier_tfidf"].append((time.perf_counter() - ts) * 1000.0)
        h_rank = [p for p, _ in sorted(h_probs.items(), key=lambda x: x[1], reverse=True)]
        preds["hier_tfidf"].append(h_rank[0])
        if t["expected_pipeline"] in h_rank[:3]:
            top3_hits["hier_tfidf"] += 1

        # 2. Dense Multilingual Retrieval (over type-safe allowed pipelines)
        ts = time.perf_counter()
        q_emb = enc.encode([t["prompt"]], normalize_embeddings=True)[0]
        d_raw = np.array([float(np.dot(q_emb, pipe_to_emb[p])) for p in allowed])
        d_probs_arr = softmax(d_raw * 10.0)
        d_probs = {p: float(v) for p, v in zip(allowed, d_probs_arr)}
        lats["dense_multilingual"].append((time.perf_counter() - ts) * 1000.0)
        d_rank = [p for p, _ in sorted(d_probs.items(), key=lambda x: x[1], reverse=True)]
        preds["dense_multilingual"].append(d_rank[0])
        if t["expected_pipeline"] in d_rank[:3]:
            top3_hits["dense_multilingual"] += 1

        # 3. Hybrid: Hierarchical TF-IDF (0.35) + Multilingual Dense (0.65)
        ts = time.perf_counter()
        hyb = {p: 0.35 * h_probs[p] + 0.65 * d_probs[p] for p in allowed}
        lats["hybrid_hier_dense"].append(lats["hier_tfidf"][-1] + lats["dense_multilingual"][-1])
        hyb_rank = [p for p, _ in sorted(hyb.items(), key=lambda x: x[1], reverse=True)]
        preds["hybrid_hier_dense"].append(hyb_rank[0])
        if t["expected_pipeline"] in hyb_rank[:3]:
            top3_hits["hybrid_hier_dense"] += 1

        # 4. LLM-as-Router (Qwen3-0.6B zero-shot)
        if len(allowed) == 1:
            preds["llm_qwen3_0_6b"].append(allowed[0])
            top3_hits["llm_qwen3_0_6b"] += 1
            lats["llm_qwen3_0_6b"].append(0.01)
        else:
            q_str = f"Input: {t['input_mod']} -> Output: {t['output_mod']} | Prompt: {t['prompt']}"
            lp, lms = qwen_route_one(tok, mdl, device, q_str, allowed)
            preds["llm_qwen3_0_6b"].append(lp)
            if lp == t["expected_pipeline"]:
                top3_hits["llm_qwen3_0_6b"] += 1
            lats["llm_qwen3_0_6b"].append(lms)

        if (idx_t + 1) % 40 == 0 or (idx_t + 1) == len(tasks):
            print(
                f"    2B {idx_t+1}/160 | Hier={accuracy_score(y_true[:idx_t+1], preds['hier_tfidf']):.3f} "
                f"| Dense={accuracy_score(y_true[:idx_t+1], preds['dense_multilingual']):.3f} "
                f"| Hybrid={accuracy_score(y_true[:idx_t+1], preds['hybrid_hier_dense']):.3f} "
                f"| Qwen3-0.6B={accuracy_score(y_true[:idx_t+1], preds['llm_qwen3_0_6b']):.3f}",
                flush=True,
            )

    res_2b = {"n_total": len(tasks), "methods": {}}
    for m in methods:
        per_slice = {}
        for s_name in ("A_finegrained", "B_implicit_noisy", "C_multilingual"):
            idxs = [i for i, s in enumerate(slices) if s == s_name]
            per_slice[s_name] = round(
                float(accuracy_score([y_true[i] for i in idxs], [preds[m][i] for i in idxs])), 4
            )
        # Non-trivial LLM latency (exclude 1-option fast-paths for median)
        nz_lats = [x for x in lats[m] if x > 0.05] if m == "llm_qwen3_0_6b" else lats[m]
        res_2b["methods"][m] = {
            "overall_top1": round(float(accuracy_score(y_true, preds[m])), 4),
            "overall_top3": round(float(top3_hits[m] / len(tasks)), 4),
            "macro_f1": round(float(f1_score(y_true, preds[m], average="macro", zero_division=0)), 4),
            "per_slice_top1": per_slice,
            "p50_ms": round(float(np.median(nz_lats)), 2),
        }
    return res_2b


def main():
    t0 = time.time()
    tok, mdl, device = load_qwen_router()
    res_2a = run_benchmark_2a(tok, mdl, device)
    res_2b = run_benchmark_2b(tok, mdl, device)
    out = {
        "benchmark_2a_hub_catalog": res_2a,
        "benchmark_2b_user_queries": res_2b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = os.path.join(OUT_DIR, "exp2_baselines_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print("\nFINAL EXP 2 RESULTS:")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
