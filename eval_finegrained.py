#!/usr/bin/env python3
"""Type-Safe Any-to-Any Fine-Grained Style & Sub-Domain Leaf Routing Benchmark (3.28M HF Hub).

Enforces Gate-0 I/O type signatures (m_in -> m_out), runs calibrated Level-1 pipeline routing
over the type-compatible subset, and ranks concrete style/domain specialist leaves via FTS5 + popularity.
"""
import json
import os
import sqlite3
import sys
import time
import numpy as np

sys.path.insert(0, "/Users/birger/RenaissanceLabs/one-model-router")
from one_model_sdk import OneModelRouter, _node_probs

DB_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db"
OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"

# Type-safe Any-to-Any pipeline signatures: (m_in, m_out) -> allowed pipelines
IO_TYPE_PIPELINES = {
    ("text", "image"): ["text-to-image"],
    ("text", "audio"): ["text-to-speech", "text-to-audio"],
    ("text", "video"): ["text-to-video"],
    ("text", "text"): ["text-generation", "translation", "summarization", "question-answering", "fill-mask", "feature-extraction", "sentence-similarity"],
    ("text", "decision"): ["text-classification", "zero-shot-classification", "token-classification", "text-ranking", "multiple-choice"],
    ("image", "image"): ["image-to-image", "image-segmentation", "object-detection", "depth-estimation", "keypoint-detection"],
    ("image", "text"): ["image-text-to-text", "image-to-text", "visual-question-answering", "image-classification", "zero-shot-image-classification"],
    ("image", "3d"): ["image-to-3d"],
    ("image", "video"): ["image-to-video"],
    ("audio", "text"): ["automatic-speech-recognition", "audio-classification", "audio-text-to-text"],
    ("audio", "audio"): ["audio-to-audio"],
    ("video", "text"): ["video-classification", "video-text-to-text"],
    ("tabular", "forecast"): ["time-series-forecasting", "tabular-regression"],
    ("tabular", "decision"): ["tabular-classification"],
}

IO_TO_MODALITY = {
    ("text", "image"): "vision",
    ("text", "audio"): "audio",
    ("text", "video"): "video",
    ("image", "text"): "multimodal",
    ("image", "image"): "vision",
    ("image", "3d"): "vision",
    ("image", "video"): "video",
    ("audio", "text"): "audio",
    ("audio", "audio"): "audio",
    ("video", "text"): "video",
    ("tabular", "decision"): "tabular_timeseries",
    ("tabular", "forecast"): "tabular_timeseries",
    ("text", "text"): "text",
    ("text", "decision"): "text",
}

FINEGRAINED_TASKS = [
    {
        "id": "manga-anime-style",
        "prompt": "Create a Japanese manga panel illustration in shonen anime style animagine",
        "input_mod": "text",
        "output_mod": "image",
        "expected_pipeline": "text-to-image",
        "leaf_keywords": ["anime", "manga", "animagine", "waifu", "anything", "pony", "illustrious", "ghibli", "niji"],
        "domain_label": "Manga / Anime Art",
    },
    {
        "id": "photorealistic-portrait",
        "prompt": "Generate a photorealistic 35mm portrait photograph studio lighting flux sdxl",
        "input_mod": "text",
        "output_mod": "image",
        "expected_pipeline": "text-to-image",
        "leaf_keywords": ["flux", "sdxl", "realistic", "photo", "realvis", "juggernaut", "stable-diffusion"],
        "domain_label": "Photorealistic Image",
    },
    {
        "id": "swedish-asr",
        "prompt": "Transcribe Swedish speech audio interview recording into Swedish text whisper",
        "input_mod": "audio",
        "output_mod": "text",
        "language": "sv",
        "expected_pipeline": "automatic-speech-recognition",
        "leaf_keywords": ["whisper", "wav2vec", "kb-whisper", "swedish", "sv"],
        "domain_label": "Swedish Speech ASR",
    },
    {
        "id": "english-tts-voice",
        "prompt": "Synthesize expressive English speech audio narration from text kokoro tts",
        "input_mod": "text",
        "output_mod": "audio",
        "expected_pipeline": "text-to-speech",
        "leaf_keywords": ["tts", "kokoro", "bark", "speech", "parler", "xtts", "vits", "piper", "orpheus", "chatterbox"],
        "domain_label": "Neural TTS",
    },
    {
        "id": "street-object-detection",
        "prompt": "Detect pedestrians cars traffic signs with bounding boxes in street image yolo detr",
        "input_mod": "image",
        "output_mod": "image",
        "expected_pipeline": "object-detection",
        "leaf_keywords": ["yolo", "detr", "rtdetr", "grounding", "owl", "detect"],
        "domain_label": "Object Detection",
    },
    {
        "id": "image-segmentation-sam",
        "prompt": "Segment foreground objects and pixel masks in high resolution photograph sam segformer",
        "input_mod": "image",
        "output_mod": "image",
        "expected_pipeline": "image-segmentation",
        "leaf_keywords": ["sam", "segformer", "mask2former", "birefnet", "rmbg", "segment"],
        "domain_label": "Image Segmentation",
    },
    {
        "id": "depth-map-3d",
        "prompt": "Estimate monocular depth map from indoor room photograph depth-anything midas",
        "input_mod": "image",
        "output_mod": "image",
        "expected_pipeline": "depth-estimation",
        "leaf_keywords": ["depth", "midas", "dpt", "marigold", "zoedepth"],
        "domain_label": "Depth Estimation",
    },
    {
        "id": "swedish-legal-decision",
        "prompt": "Classify Swedish public administration decision case for CSN student aid eligibility",
        "input_mod": "text",
        "output_mod": "decision",
        "language": "sv",
        "expected_pipeline": "text-classification",
        "leaf_keywords": ["swedish", "sv", "kb", "bert", "deberta", "nli", "decision", "xlm", "roberta", "scandi", "saga"],
        "domain_label": "Swedish Legal Decision",
    },
    {
        "id": "zero-shot-eu-routing",
        "prompt": "Zero-shot multilingual NLI classification of European regulatory text into candidate labels",
        "input_mod": "text",
        "output_mod": "decision",
        "expected_pipeline": "zero-shot-classification",
        "leaf_keywords": ["nli", "xnli", "deberta", "bart", "zero-shot", "mnli"],
        "domain_label": "Zero-Shot NLI",
    },
    {
        "id": "financial-sentiment",
        "prompt": "Classify earnings call transcript sentences into positive negative neutral financial sentiment finbert",
        "input_mod": "text",
        "output_mod": "decision",
        "expected_pipeline": "text-classification",
        "leaf_keywords": ["finbert", "finance", "sentiment", "financial", "roberta"],
        "domain_label": "Financial Sentiment",
    },
    {
        "id": "rerank-rag-docs",
        "prompt": "Rerank retrieved search passages by query relevance score bge-reranker cross-encoder",
        "input_mod": "text",
        "output_mod": "decision",
        "expected_pipeline": "text-ranking",
        "leaf_keywords": ["rerank", "bge", "cross-encoder", "jina", "ms-marco", "mxbai"],
        "domain_label": "RAG Reranking",
    },
    {
        "id": "biomedical-ner",
        "prompt": "Extract disease drug gene named entities from clinical PubMed notes token ner biobert",
        "input_mod": "text",
        "output_mod": "decision",
        "expected_pipeline": "token-classification",
        "leaf_keywords": ["ner", "bio", "med", "clinical", "gliner", "pubmed", "scibert", "bert"],
        "domain_label": "Biomedical NER",
    },
    {
        "id": "python-code-gen",
        "prompt": "Generate clean Python and SQL functions with unit tests qwen-coder starcoder",
        "input_mod": "text",
        "output_mod": "text",
        "expected_pipeline": "text-generation",
        "leaf_keywords": ["coder", "code", "starcoder", "qwen", "deepseek", "llama"],
        "domain_label": "Code Generation",
    },
    {
        "id": "document-vlm-ocr",
        "prompt": "Read scanned invoice PDF image and extract structured table fields into JSON qwen-vl ocr",
        "input_mod": "image",
        "output_mod": "text",
        "expected_pipeline": "image-text-to-text",
        "leaf_keywords": ["vl", "ocr", "vision", "qwen", "pixtral", "internvl", "gemma", "florence", "got", "smolvlm"],
        "domain_label": "Document VLM / OCR",
    },
    {
        "id": "video-generation",
        "prompt": "Generate short cinematic animation video clip from text description wan hunyuan cogvideo",
        "input_mod": "text",
        "output_mod": "video",
        "expected_pipeline": "text-to-video",
        "leaf_keywords": ["wan", "hunyuan", "cogvideo", "ltx", "mochi", "video", "animate"],
        "domain_label": "Text-to-Video",
    },
    {
        "id": "time-series-forecast",
        "prompt": "Forecast hourly electricity demand time series for next 24 steps chronos timesfm",
        "input_mod": "tabular",
        "output_mod": "forecast",
        "expected_pipeline": "time-series-forecasting",
        "leaf_keywords": ["chronos", "timesfm", "moirai", "lag-llama", "time", "forecast", "patchtst"],
        "domain_label": "Time-Series Forecast",
    },
]


def route_typesafe(rtr: OneModelRouter, prompt: str, in_mod: str, out_mod: str, language=None):
    mod_realm = IO_TO_MODALITY.get((in_mod, out_mod), in_mod)
    allowed = IO_TYPE_PIPELINES.get((in_mod, out_mod))
    X = rtr.encode_omni_envelope(prompt, modalities=[mod_realm], language=language)
    if allowed and len(allowed) == 1:
        return allowed[0], 1.0
    # Score with Level-1 modality router (or Meta-Decision Router for decision output)
    node = rtr.meta_dec if out_mod == "decision" else rtr.l1[mod_realm]
    probs = _node_probs(node, X)
    if allowed:
        masked = {k: probs.get(k, 1e-6) for k in allowed}
        tot = sum(masked.values())
        masked = {k: v / tot for k, v in masked.items()}
        best_p, conf = max(masked.items(), key=lambda kv: kv[1])
        return best_p, conf
    return max(probs.items(), key=lambda kv: kv[1])


def query_fast_leaves(conn, pipeline_tag: str, prompt: str, language=None, top_k: int = 5):
    cur = conn.cursor()
    stop = {"with", "from", "into", "that", "this", "create", "generate", "make", "accurate", "short", "high", "clean", "natural", "style", "panel", "next", "steps", "text", "image", "audio", "video"}
    toks = [w.lower() for w in "".join(c if c.isalnum() else " " for c in prompt).split() if len(w) >= 3 and w.lower() not in stop]

    # Fast indexed fetch: top 500 models in this pipeline bucket (using pipeline_tag index)
    if language:
        rows = cur.execute(
            """
            SELECT m.id, m.downloads, m.likes, m.license, m.library
            FROM models m JOIN tags t ON m.rid = t.rid
            WHERE m.pipeline_tag = ? AND m.disabled = 0 AND t.kind = 'language' AND t.value = ?
            ORDER BY m.downloads DESC, m.likes DESC LIMIT 250
            """,
            (pipeline_tag, language),
        ).fetchall()
    else:
        rows = cur.execute(
            """
            SELECT m.id, m.downloads, m.likes, m.license, m.library
            FROM models m
            WHERE m.pipeline_tag = ? AND m.disabled = 0
            ORDER BY m.downloads DESC, m.likes DESC LIMIT 500
            """,
            (pipeline_tag,),
        ).fetchall()

    # Also grab top FTS5 matches (no ORDER BY in SQLite so it's instant ~5ms!)
    if toks:
        for kw in toks[:5]:
            if len(kw) < 4:
                continue
            try:
                fts_rids = [r[0] for r in cur.execute("SELECT rowid FROM fts WHERE fts MATCH ? LIMIT 80", (kw,)).fetchall()]
                if fts_rids:
                    ph = ",".join("?" for _ in fts_rids)
                    extra = cur.execute(
                        "SELECT id, downloads, likes, license, library FROM models WHERE rid IN (%s) AND pipeline_tag = ? AND disabled = 0" % ph,
                        fts_rids + [pipeline_tag],
                    ).fetchall()
                    rows.extend(extra)
            except Exception:
                pass

    seen = {}
    for mid, dl, likes, lic, lib in rows:
        if mid not in seen:
            seen[mid] = (int(dl or 0), int(likes or 0), lic or "unknown", lib or "")

    scored = []
    for mid, (dl, likes, lic, lib) in seen.items():
        mid_l = mid.lower()
        kw_hits = sum(1 for kw in toks if kw in mid_l)
        pop = np.log1p(dl) * 0.65 + np.log1p(likes) * 0.85
        total_score = kw_hits * 6.0 + pop
        scored.append((total_score, kw_hits, mid, dl, likes, lic, lib))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"model_id": mid, "score": round(float(sc), 2), "downloads_30d": dl, "likes": likes, "license": lic}
        for sc, hits, mid, dl, likes, lic, lib in scored[:top_k]
    ]


def main():
    rtr = OneModelRouter()
    conn = sqlite3.connect(DB_PATH)
    results = []
    pipe_hits = 0
    leaf_top1_hits = 0
    leaf_top5_hits = 0
    mrr_sum = 0.0
    latencies = []

    for task in FINEGRAINED_TASKS:
        t0 = time.time()
        sel_pipe, conf = route_typesafe(rtr, task["prompt"], task["input_mod"], task["output_mod"], language=task.get("language"))
        leaves = query_fast_leaves(conn, sel_pipe, task["prompt"], language=task.get("language"), top_k=5)
        ms = 1000.0 * (time.time() - t0)
        latencies.append(ms)

        p_ok = (sel_pipe == task["expected_pipeline"])
        if p_ok:
            pipe_hits += 1

        kws = task["leaf_keywords"]
        first_rank = None
        for idx, lf in enumerate(leaves):
            if any(k in lf["model_id"].lower() for k in kws):
                first_rank = idx + 1
                break
        if first_rank == 1:
            leaf_top1_hits += 1
        if first_rank is not None:
            leaf_top5_hits += 1
            mrr_sum += 1.0 / first_rank

        results.append({
            "id": task["id"],
            "domain_label": task["domain_label"],
            "io_pair": "%s -> %s" % (task["input_mod"], task["output_mod"]),
            "expected_pipeline": task["expected_pipeline"],
            "routed_pipeline": sel_pipe,
            "pipeline_correct": p_ok,
            "confidence": round(float(conf), 4),
            "leaf_match_rank": first_rank,
            "latency_ms": round(ms, 1),
            "top3_leaves": [l["model_id"] for l in leaves[:3]],
        })
        print(
            "%-22s | %-11s | %-28s (%s) | top1: %-42s | r=%s | %.0fms"
            % (
                task["domain_label"],
                "%s->%s" % (task["input_mod"], task["output_mod"]),
                sel_pipe,
                "OK" if p_ok else "MISS",
                leaves[0]["model_id"][:42] if leaves else "NONE",
                str(first_rank),
                ms,
            )
        )

    n = len(FINEGRAINED_TASKS)
    summary = {
        "n_tasks": n,
        "pipeline_top1_acc": round(pipe_hits / n, 4),
        "leaf_style_top1_acc": round(leaf_top1_hits / n, 4),
        "leaf_style_top5_acc": round(leaf_top5_hits / n, 4),
        "leaf_mrr_at_5": round(mrr_sum / n, 4),
        "median_e2e_latency_ms": round(float(np.median(latencies)), 1),
        "tasks": results,
    }
    out_path = os.path.join(OUT_DIR, "finegrained_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "tasks"}))


if __name__ == "__main__":
    main()
