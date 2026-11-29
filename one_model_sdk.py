#!/usr/bin/env python3
"""One Model to Rule Them All — Omni-Modal Hierarchical Decision Router SDK.

Accepts any input modality (text, image, audio, video, tabular, RL/robotics, multimodal),
runs a 4-level calibrated decision hierarchy in O(b log_b N) time, and resolves concrete
leaf models directly from the 3,278,257-model Hugging Face Hub index (hfmodels.db).
"""
import argparse
import json
import os
import pickle
import sqlite3
import time
from typing import Any, Dict, List, Optional
import numpy as np

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
DB_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db"
ROUTER_PKL = os.path.join(OUT_DIR, "one_model_router.pkl")

MODALITY_TOKENS = {
    "text": "<tok:text> <modality:utf8_sequence>",
    "image": "<tok:image> <modality:rgb_patch_grid>",
    "vision": "<tok:image> <modality:rgb_patch_grid>",
    "audio": "<tok:audio> <modality:pcm_mel_frames>",
    "video": "<tok:video> <modality:spatiotemporal_frames>",
    "tabular": "<tok:table> <modality:numeric_series>",
    "tabular_timeseries": "<tok:table> <modality:numeric_series>",
    "rl": "<tok:state_action> <modality:policy_control>",
    "rl_robotics": "<tok:state_action> <modality:policy_control>",
    "multimodal": "<tok:text> <tok:image> <tok:omni_fusion>",
}


def _softmax_t(logits: np.ndarray, t: float) -> np.ndarray:
    s = logits / t
    s = s - np.max(s)
    ex = np.exp(s)
    return ex / np.sum(ex)


def _node_probs(node: dict, X) -> Dict[str, float]:
    clf = node["clf"]
    classes = node["classes"]
    if len(classes) == 1:
        return {classes[0]: 1.0}
    logits = clf.decision_function(X)[0]
    if np.ndim(logits) == 0:
        logits = np.array([-float(logits), float(logits)])
    probs = _softmax_t(np.asarray(logits, dtype=np.float64), node["temperature"])
    return {c: float(p) for c, p in zip(classes, probs)}


class OneModelRouter:
    """Divide-and-conquer 4-level calibrated router over the entire Hugging Face Hub."""

    def __init__(self, pkl_path: str = ROUTER_PKL, db_path: str = DB_PATH):
        with open(pkl_path, "rb") as f:
            b = pickle.load(f)
        self.vec = b["vectorizer"]
        self.l0 = b["level0_modality"]
        self.l1 = b["level1_pipelines"]
        self.l2 = b["level2_domain"]
        self.meta_dec = b["meta_decision_router"]
        self.db_path = db_path if os.path.exists(db_path) else None

    def encode_omni_envelope(
        self,
        prompt: str,
        modalities: Optional[List[str]] = None,
        language: Optional[str] = None,
        library: Optional[str] = None,
    ):
        mods = modalities or ["text"]
        if len(mods) > 1:
            tok_prefix = MODALITY_TOKENS["multimodal"]
        else:
            tok_prefix = MODALITY_TOKENS.get(mods[0].lower(), MODALITY_TOKENS["text"])
        parts = [tok_prefix]
        if library:
            parts.append("lib:" + library)
        if language:
            parts.append("language:" + language)
        parts.append(prompt)
        return self.vec.transform([" | ".join(parts)])

    def _query_leaf_models(
        self,
        pipeline_tag: str,
        language: Optional[str] = None,
        permissive_only: bool = False,
        top_k: int = 5,
    ) -> List[dict]:
        if not self.db_path:
            return []
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        where = ["m.pipeline_tag = ?", "m.disabled = 0"]
        params: List[Any] = [pipeline_tag]
        if permissive_only:
            where.append("m.license_class IN ('permissive', 'public-domain')")
        if language:
            q = (
                "SELECT m.id, m.downloads, m.likes, m.license, m.library, m.params "
                "FROM models m JOIN tags t ON m.rid = t.rid "
                "WHERE " + " AND ".join(where) + " AND t.kind = 'language' AND t.value = ? "
                "ORDER BY m.downloads DESC, m.likes DESC LIMIT ?"
            )
            params.extend([language, top_k])
        else:
            q = (
                "SELECT m.id, m.downloads, m.likes, m.license, m.library, m.params "
                "FROM models m WHERE " + " AND ".join(where) + " "
                "ORDER BY m.downloads DESC, m.likes DESC LIMIT ?"
            )
            params.append(top_k)
        rows = cur.execute(q, params).fetchall()
        conn.close()
        return [
            {
                "model_id": r[0],
                "url": "https://huggingface.co/" + r[0],
                "downloads_30d": int(r[1] or 0),
                "likes": int(r[2] or 0),
                "license": r[3] or "unknown",
                "library": r[4] or "",
                "params": int(r[5] or 0),
            }
            for r in rows
        ]

    def route(
        self,
        prompt: str,
        modalities: Optional[List[str]] = None,
        language: Optional[str] = None,
        library: Optional[str] = None,
        decision_only: bool = False,
        permissive_only: bool = False,
        confidence_threshold: float = 0.70,
        top_k: int = 5,
    ) -> dict:
        t0 = time.time()
        X = self.encode_omni_envelope(prompt, modalities=modalities, language=language, library=library)

        # Level 0: Omni-Modal Modality Decision
        p_l0 = _node_probs(self.l0, X)
        top_mod, mod_conf = max(p_l0.items(), key=lambda kv: kv[1])

        # Level 1: Pipeline Decision (scoped to top modality, or dedicated 10-way Meta-Decision Router)
        if decision_only:
            p_l1 = _node_probs(self.meta_dec, X)
        else:
            p_l1 = _node_probs(self.l1[top_mod], X)
        top_pipe, pipe_conf = max(p_l1.items(), key=lambda kv: kv[1])

        # Level 2: Domain Decision
        p_l2 = _node_probs(self.l2, X)
        top_dom, dom_conf = max(p_l2.items(), key=lambda kv: kv[1])

        joint_conf = pipe_conf if decision_only else (mod_conf * pipe_conf)
        abstain = joint_conf < confidence_threshold

        # Level 3: Concrete Hub Leaf Ranking
        leaves = self._query_leaf_models(
            top_pipe, language=language, permissive_only=permissive_only, top_k=top_k
        )
        elapsed_ms = 1000.0 * (time.time() - t0)

        return {
            "selected_pipeline": top_pipe,
            "joint_confidence": round(joint_conf, 4),
            "abstain": abstain,
            "latency_ms": round(elapsed_ms, 2),
            "hierarchy": {
                "level_0_modality": {"decision": top_mod, "confidence": round(mod_conf, 4)},
                "level_1_pipeline": {
                    "decision": top_pipe,
                    "confidence": round(pipe_conf, 4),
                    "mode": "meta_decision_hub" if decision_only else "full_hub",
                },
                "level_2_domain": {"decision": top_dom, "confidence": round(dom_conf, 4)},
            },
            "level_3_leaf_models": leaves,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", help="Task description or input summary")
    ap.add_argument("--modalities", nargs="+", default=["text"])
    ap.add_argument("--language", default=None)
    ap.add_argument("--decision-only", action="store_true")
    ap.add_argument("--permissive-only", action="store_true")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    rtr = OneModelRouter()
    res = rtr.route(
        args.prompt,
        modalities=args.modalities,
        language=args.language,
        decision_only=args.decision_only,
        permissive_only=args.permissive_only,
        top_k=args.top_k,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
