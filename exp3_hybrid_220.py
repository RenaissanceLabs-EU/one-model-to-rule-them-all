#!/usr/bin/env python3
"""Experiment 3 (Upgraded): 220-Task Fine-Grained, Implicit, Multilingual, Omni-Modal & OOD Abstention Benchmark.

Compares TF-IDF 4-Level Hierarchy vs. Hybrid (Type-Safe Gate-0 + Multilingual MiniLM-L12 + Hierarchy)
across all 5 slices (220 total tasks), plus calibrated Selective Accuracy, ECE, and OOD Abstention AUROC.
"""
import json
import math
import os
import sqlite3
import sys
import time
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "/Users/birger/RenaissanceLabs/one-model-router")
from one_model_sdk import OneModelRouter, _node_probs
from eval_finegrained import IO_TYPE_PIPELINES, IO_TO_MODALITY
from exp2_baselines import PIPELINE_DESCRIPTIONS, softmax
from exp3_finegrained_220 import (
    build_slice_a,
    build_slice_b,
    build_slice_c,
    build_slice_d,
    build_slice_e,
    compute_auroc,
)

DB_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db"
OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"


def main():
    t0 = time.time()
    router = OneModelRouter()
    enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    pipe_names = sorted(PIPELINE_DESCRIPTIONS.keys())
    pipe_descs = [f"{p.replace('-', ' ')}: {PIPELINE_DESCRIPTIONS[p]}" for p in pipe_names]
    pipe_embs = enc.encode(pipe_descs, normalize_embeddings=True)
    pipe_to_emb = {p: pipe_embs[i] for i, p in enumerate(pipe_names)}

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    slice_a = build_slice_a()
    slice_b = build_slice_b()
    slice_c = build_slice_c()
    slice_d = build_slice_d()
    slice_e = build_slice_e()

    def eval_slice(tasks, check_leaf=False):
        top1_h = top3_h = leaf_h = 0
        confs = []
        corrs = []
        lats = []
        for t in tasks:
            ts = time.perf_counter()
            io_key = (t["input_mod"], t["output_mod"])
            allowed = IO_TYPE_PIPELINES[io_key]
            mod_name = IO_TO_MODALITY[io_key]

            # Lexical hierarchy posterior
            X = router.encode_omni_envelope(t["prompt"], modalities=[mod_name], language=t.get("language"))
            p_l0 = _node_probs(router.l0, X)
            p_l1 = _node_probs(router.l1[mod_name], X) if mod_name in router.l1 else {allowed[0]: 1.0}
            h_raw = {p: p_l1.get(p, 1e-6) for p in allowed}
            hz = sum(h_raw.values()) or 1.0
            h_probs = {p: v / hz for p, v in h_raw.items()}

            # Multilingual dense posterior
            q_emb = enc.encode([t["prompt"]], normalize_embeddings=True)[0]
            d_raw = np.array([float(np.dot(q_emb, pipe_to_emb[p])) for p in allowed])
            d_probs_arr = softmax(d_raw * 10.0)
            d_probs = {p: float(v) for p, v in zip(allowed, d_probs_arr)}

            # Calibrated hybrid fusion (0.25 lexical + 0.75 multilingual dense)
            fused = {p: 0.25 * h_probs[p] + 0.75 * d_probs[p] for p in allowed}
            ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
            top1_pipe, top1_p = ranked[0]
            top3_pipes = [p for p, _ in ranked[:3]]
            joint_conf = float(p_l0.get(mod_name, 1.0) * top1_p)

            is_ok = top1_pipe == t["expected_pipeline"]
            top1_h += int(is_ok)
            top3_h += int(t["expected_pipeline"] in top3_pipes)

            if check_leaf and t.get("leaf_keywords"):
                lang = t.get("language")
                if lang:
                    rows = cur.execute(
                        "SELECT m.id FROM models m JOIN tags tg ON m.rid = tg.rid "
                        "WHERE m.pipeline_tag = ? AND m.disabled = 0 AND tg.kind = 'language' AND tg.value = ? "
                        "ORDER BY m.downloads DESC LIMIT 10",
                        (top1_pipe, lang),
                    ).fetchall()
                else:
                    rows = cur.execute(
                        "SELECT m.id FROM models m WHERE m.pipeline_tag = ? AND m.disabled = 0 "
                        "ORDER BY m.downloads DESC LIMIT 15",
                        (top1_pipe,),
                    ).fetchall()
                q_toks = set(w.lower() for w in t["prompt"].replace("-", " ").split() if len(w) > 2)
                best_id, best_s = "", -1.0
                for ri, (mid,) in enumerate(rows):
                    ml = mid.lower()
                    s = sum(1 for w in q_toks if w in ml) * 2.0 + 1.0 / (ri + 1)
                    if s > best_s:
                        best_s, best_id = s, ml
                if is_ok and any(kw in best_id for kw in t["leaf_keywords"]):
                    leaf_h += 1

            lats.append((time.perf_counter() - ts) * 1000.0)
            confs.append(joint_conf)
            corrs.append(1 if is_ok else 0)

        res = {
            "n": len(tasks),
            "pipeline_top1": round(top1_h / len(tasks), 4),
            "pipeline_top3": round(top3_h / len(tasks), 4),
            "mean_conf": round(float(np.mean(confs)), 4),
            "p50_ms": round(float(np.median(lats)), 2),
        }
        if check_leaf:
            res["leaf_keyword_hit_rate"] = round(leaf_h / len(tasks), 4)
        return res, confs, corrs

    res_a, conf_a, corr_a = eval_slice(slice_a, check_leaf=True)
    res_b, conf_b, corr_b = eval_slice(slice_b, check_leaf=False)
    res_c, conf_c, corr_c = eval_slice(slice_c, check_leaf=False)

    # Slice D: Omni-modal disambiguation (30 tasks: identical ambiguous text x 3 input modalities)
    # Note: for image+text, IO_TO_MODALITY[("image","text")] = "multimodal", so pass ["image","text"]
    d_omni_ok = 0
    d_text_ok = 0
    for t in slice_d:
        mods = ["image", "text"] if t["input_mod"] == "image" else [t["input_mod"]]
        X_omni = router.encode_omni_envelope(t["prompt"], modalities=mods)
        pred_omni = max(_node_probs(router.l0, X_omni).items(), key=lambda x: x[1])[0]
        if pred_omni == t["expected_l0_modality"]:
            d_omni_ok += 1

        X_txt = router.encode_omni_envelope(t["prompt"], modalities=["text"])
        pred_txt = max(_node_probs(router.l0, X_txt).items(), key=lambda x: x[1])[0]
        if pred_txt == t["expected_l0_modality"]:
            d_text_ok += 1

    res_d = {
        "n": len(slice_d),
        "omni_modal_l0_acc": round(d_omni_ok / len(slice_d), 4),
        "text_only_l0_acc": round(d_text_ok / len(slice_d), 4),
        "disambiguation_gain": round((d_omni_ok - d_text_ok) / len(slice_d), 4),
    }

    # Slice E: OOD / Abstention detection via max dense cosine similarity to any ML pipeline prototype
    id_prompts = [t["prompt"] for t in (slice_a + slice_b + slice_c)]
    ood_prompts = [t["prompt"] for t in slice_e]
    id_embs = enc.encode(id_prompts, normalize_embeddings=True)
    ood_embs = enc.encode(ood_prompts, normalize_embeddings=True)
    id_max_sim = np.max(id_embs @ pipe_embs.T, axis=1)
    ood_max_sim = np.max(ood_embs @ pipe_embs.T, axis=1)
    auroc_dense = compute_auroc([1] * len(id_max_sim) + [0] * len(ood_max_sim), list(id_max_sim) + list(ood_max_sim))

    # Abstention at cosine threshold 0.35 (report TPR on ID and Rejection rate on OOD)
    thr_ood = 0.35
    id_accept_rate = float(np.mean(id_max_sim >= thr_ood))
    ood_reject_rate = float(np.mean(ood_max_sim < thr_ood))

    # Selective accuracy & 10-bin ECE across all 160 typed queries
    all_confs = np.array(conf_a + conf_b + conf_c)
    all_corrs = np.array(corr_a + corr_b + corr_c)
    selective = {}
    for thr in (0.5, 0.7, 0.85, 0.9):
        m = all_confs >= thr
        selective[str(thr)] = {
            "coverage": round(float(np.mean(m)), 4),
            "accuracy": round(float(np.mean(all_corrs[m])), 4) if np.any(m) else 0.0,
        }
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (all_confs >= lo) & (all_confs < hi if b < 9 else all_confs <= hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(all_corrs[m])) - float(np.mean(all_confs[m])))

    conn.close()
    out = {
        "total_tasks": 220,
        "slice_a_finegrained": res_a,
        "slice_b_implicit_noisy": res_b,
        "slice_c_multilingual": res_c,
        "slice_d_omni_disambiguation": res_d,
        "slice_e_ood_abstention": {
            "n_id": len(id_max_sim),
            "n_ood": len(ood_max_sim),
            "mean_id_max_cos": round(float(np.mean(id_max_sim)), 4),
            "mean_ood_max_cos": round(float(np.mean(ood_max_sim)), 4),
            "id_vs_ood_auroc": round(float(auroc_dense), 4),
            "threshold": thr_ood,
            "id_accept_rate": round(id_accept_rate, 4),
            "ood_reject_rate": round(ood_reject_rate, 4),
        },
        "overall_abc_160": {
            "pipeline_top1": round(float(np.mean(all_corrs)), 4),
            "ece_10": round(float(ece), 4),
            "selective_accuracy": selective,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = os.path.join(OUT_DIR, "exp3_hybrid_220_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
