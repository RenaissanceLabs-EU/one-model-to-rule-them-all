#!/usr/bin/env python3
"""Experiment 3: 220-Task Scaled Fine-Grained, Implicit, Multilingual, Omni-Modal & OOD/Abstention Benchmark.

Slices:
  A. Fine-grained niche leaves (80 tasks: 20 domains x 4 phrasings)
  B. Implicit / noisy user phrasing with zero pipeline/model keywords (40 tasks)
  C. Multilingual queries in Swedish, German, French, Spanish, Japanese (40 tasks)
  D. Omni-modal disambiguation: identical ambiguous text paired with different input modalities (30 tasks)
  E. OOD / impossible / underspecified abstention slice (30 tasks) -> AUROC, ECE, selective accuracy
"""
import json
import math
import os
import sqlite3
import sys
import time
from collections import defaultdict
import numpy as np

sys.path.insert(0, "/Users/birger/RenaissanceLabs/one-model-router")
from one_model_sdk import OneModelRouter, _node_probs
from eval_finegrained import IO_TYPE_PIPELINES, IO_TO_MODALITY

DB_PATH = "/Users/birger/RenaissanceLabs/hfmodels/hfmodels.db"
OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"


def build_slice_a():
    """80 fine-grained niche leaf tasks (20 niches x 4 distinct prompts)."""
    niches = [
        ("manga-anime", "text", "image", "text-to-image", None,
         ["anime", "manga", "animagine", "waifu", "pony", "illustrious", "ghibli", "niji", "flux", "sdxl"],
         [
             "Draw a shonen manga battle scene in vibrant anime art style",
             "Create a Japanese manga panel illustration with cel shading and speed lines",
             "Generate an anime character portrait in Studio Ghibli watercolor aesthetic",
             "Render a cyberpunk anime cityscape illustration in manga ink style",
         ]),
        ("photorealism", "text", "image", "text-to-image", None,
         ["flux", "sdxl", "realistic", "photo", "realvis", "juggernaut", "stable-diffusion"],
         [
             "Generate a photorealistic 35mm portrait photograph with soft studio lighting",
             "Create an ultra-realistic architectural photograph of a Nordic cabin in snow",
             "Produce a high-resolution realistic food photography shot on marble table",
             "Synthesize a photorealistic street photograph at golden hour in Stockholm",
         ]),
        ("swedish-asr", "audio", "text", "automatic-speech-recognition", "sv",
         ["whisper", "wav2vec", "kb-whisper", "swedish", "sv"],
         [
             "Transcribe this Swedish podcast interview recording into Swedish text",
             "Convert Swedish spoken parliamentary speech audio into an accurate transcript",
             "Speech-to-text transcription of a Swedish customer support phone call",
             "Transcribe spoken Swedish lecture audio with punctuation",
         ]),
        ("english-tts", "text", "audio", "text-to-speech", None,
         ["tts", "kokoro", "bark", "speech", "parler", "xtts", "vits", "piper", "orpheus", "chatterbox", "mms"],
         [
             "Synthesize expressive English speech narration from this audiobook paragraph",
             "Convert written newsletter text into natural sounding spoken audio",
             "Generate clear studio quality voiceover speech from a script",
             "Read this English article aloud using neural text to speech synthesis",
         ]),
        ("audio-tagging", "audio", "text", "audio-classification", None,
         ["ast", "wav2vec", "hubert", "yamnet", "pann", "clap", "audio", "sound", "emotion"],
         [
             "Classify the environmental sound event in this audio clip such as siren or dog bark",
             "Detect speaker emotion happy angry sad neutral from this voice recording",
             "Identify the musical genre of this 10 second audio track",
             "Classify acoustic scene indoor office street traffic from microphone audio",
         ]),
        ("object-detection", "image", "image", "object-detection", None,
         ["yolo", "detr", "rtdetr", "grounding", "owl", "detect"],
         [
             "Detect pedestrians cyclists and traffic signs with bounding boxes in street photo",
             "Locate all vehicles and license plates inside this highway camera frame",
             "Find bounding boxes for retail products on this supermarket shelf image",
             "Detect safety helmets and vests on construction workers in site photo",
         ]),
        ("image-segmentation", "image", "image", "image-segmentation", None,
         ["sam", "segformer", "mask2former", "birefnet", "rmbg", "segment", "oneformer"],
         [
             "Segment foreground objects and return pixel-level masks for this photo",
             "Perform semantic segmentation of road sidewalk buildings and sky in street scene",
             "Remove the background with a crisp alpha mask around the product photo",
             "Produce instance segmentation masks for every cell in this microscopy image",
         ]),
        ("depth-estimation", "image", "image", "depth-estimation", None,
         ["depth", "midas", "dpt", "marigold", "zoedepth"],
         [
             "Estimate a dense monocular depth map from this indoor room photograph",
             "Compute relative distance depth estimation for robotics navigation camera frame",
             "Predict a 3D depth map from a single outdoor landscape photo",
             "Generate a depth buffer map from this architectural street image",
         ]),
        ("image-to-3d", "image", "3d", "image-to-3d", None,
         ["3d", "tripo", "trellis", "hunyuan3d", "instantmesh", "zero123", "wonder3d", "shap"],
         [
             "Reconstruct a textured 3D mesh asset from this single product photograph",
             "Convert a front-view character concept image into a 3D printable geometry mesh",
             "Generate a 3D object model from one studio image of a wooden chair",
             "Turn this isometric game prop image into a textured 3D mesh",
         ]),
        ("text-to-video", "text", "video", "text-to-video", None,
         ["wan", "hunyuan", "cogvideo", "ltx", "mochi", "animatediff", "svd", "video", "skyreels"],
         [
             "Generate a cinematic 5 second video of ocean waves crashing on rocky cliffs",
             "Create a smooth aerial drone video flying over a misty pine forest at dawn",
             "Synthesize a short animated video clip of a cat chasing fireflies in a garden",
             "Produce a slow motion video of espresso pouring into a glass cup",
         ]),
        ("image-to-video", "image", "video", "image-to-video", None,
         ["i2v", "svd", "wan", "cogvideo", "ltx", "hunyuan", "video", "kling", "framepack"],
         [
             "Animate this still landscape photograph into a 4 second moving video with drifting clouds",
             "Bring this portrait illustration to life with subtle head movement and blinking",
             "Create a camera pan video starting from this architectural exterior photo",
             "Turn this product hero image into a rotating showcase video clip",
         ]),
        ("doc-vqa", "image", "text", "image-text-to-text", None,
         ["qwen", "vl", "internvl", "llava", "pixtral", "smolvlm", "gemma", "florence", "ocr", "molmo", "phi"],
         [
             "Read the scanned invoice image and extract the total amount and due date",
             "Analyze this bar chart screenshot and explain which quarter had highest revenue",
             "Inspect this medical lab report photo and answer questions about the values",
             "Read handwritten notes from this whiteboard photograph into structured text",
         ]),
        ("image-classification", "image", "text", "image-classification", None,
         ["vit", "resnet", "convnext", "swin", "eva", "dinov2", "efficientnet", "mobilenet", "clip"],
         [
             "Classify the plant leaf disease category shown in this agricultural photograph",
             "Identify the dog breed in this pet photo using image classification",
             "Categorize this satellite tile as forest urban water or cropland",
             "Classify chest radiograph image into normal or pneumonia diagnostic class",
         ]),
        ("swedish-gov-decision", "text", "decision", "text-classification", "sv",
         ["bert", "kb", "swedish", "xlm", "roberta", "decision", "nordic", "electra", "modernbert", "deberta"],
         [
             "Classify Swedish government agency appeal decision as bifall avslag or delvis bifall",
             "Predict administrative ruling outcome for Swedish regulatory compliance case",
             "Categorize Swedish municipal permit application text into approval decision class",
             "Score legal case decision outcome in Swedish public administration document",
         ]),
        ("finance-sentiment", "text", "decision", "text-classification", None,
         ["finbert", "finance", "sentiment", "roberta", "deberta", "bert", "distilbert", "modernbert"],
         [
             "Classify earnings call transcript sentence as bullish bearish or neutral financial sentiment",
             "Detect credit risk and negative sentiment in quarterly banking press release",
             "Score market sentiment polarity of financial news headline about inflation",
             "Classify investor report paragraph into positive negative or neutral outlook",
         ]),
        ("biomedical-ner", "text", "decision", "token-classification", None,
         ["bio", "med", "ner", "pubmed", "clinical", "bert", "roberta", "gliner", "token"],
         [
             "Extract disease names drug dosages and gene entities from clinical discharge note",
             "Perform named entity recognition for chemical compounds in PubMed abstract",
             "Tag symptoms medications and anatomical sites in medical case report text",
             "Identify biomedical entities proteins and pathways in biology paper paragraph",
         ]),
        ("text-reranking", "text", "decision", "text-ranking", None,
         ["rerank", "bge", "jina", "ms-marco", "cross-encoder", "mxbai", "colbert", "qwen"],
         [
             "Rerank top 20 candidate search passages by relevance to a technical RAG query",
             "Score query-document pairs to order retrieved knowledge base snippets",
             "Cross-encoder relevance ranking of legal statute excerpts for a user question",
             "Sort retrieved customer FAQ paragraphs from most to least relevant",
         ]),
        ("zero-shot-triage", "text", "decision", "zero-shot-classification", None,
         ["nli", "deberta", "bart", "xlm", "mnli", "zero-shot", "bge", "modernbert"],
         [
             "Zero-shot classify incoming support ticket into arbitrary custom department labels",
             "Assign unseen topic categories to news articles without task-specific finetuning",
             "Route user feedback into dynamic custom taxonomy labels using NLI zero-shot",
             "Classify policy clauses against user-provided compliance tags with no training examples",
         ]),
        ("code-generation", "text", "text", "text-generation", None,
         ["qwen", "coder", "deepseek", "llama", "starcoder", "mistral", "gemma", "phi", "gpt"],
         [
             "Write a Python async FastAPI endpoint with Pydantic validation and unit tests",
             "Generate an optimized Rust implementation of a lock-free ring buffer",
             "Implement a SQL window function query to compute 7-day rolling retention",
             "Refactor this TypeScript React hook to avoid unnecessary re-renders",
         ]),
        ("timeseries-forecast", "tabular", "forecast", "time-series-forecasting", None,
         ["chronos", "timesfm", "moirai", "lag-llama", "patchtst", "tabpfn", "forecast", "granite", "ttm"],
         [
             "Forecast hourly electricity grid demand for the next 48 hours from historical CSV",
             "Predict weekly retail SKU sales volume over the next quarter using time series data",
             "Generate probabilistic multi-step forecasts for server CPU utilization telemetry",
             "Forecast daily solar power generation from historical weather and output series",
         ]),
    ]
    tasks = []
    for nid, im, om, exp_pipe, lang, kws, prompts in niches:
        for j, p in enumerate(prompts):
            tasks.append({
                "id": f"A-{nid}-{j+1}",
                "slice": "A_finegrained",
                "prompt": p,
                "input_mod": im,
                "output_mod": om,
                "language": lang,
                "expected_pipeline": exp_pipe,
                "leaf_keywords": kws,
            })
    return tasks


def build_slice_b():
    """40 implicit / noisy user prompts that NEVER name a pipeline or model."""
    raw = [
        ("text", "image", "text-to-image", "I need a cool poster for my indie sci-fi band concert tonight"),
        ("text", "image", "text-to-image", "make me a cute watercolor fox wearing a scarf for a birthday card"),
        ("text", "image", "text-to-image", "can u whip up a logo concept of a golden owl on dark navy"),
        ("text", "image", "text-to-image", "paint an oil canvas of medieval Stockholm harbor in winter"),
        ("audio", "text", "automatic-speech-recognition", "turn this 20 minute team standup recording into written notes"),
        ("audio", "text", "automatic-speech-recognition", "what did my doctor just say in this voice memo"),
        ("audio", "text", "automatic-speech-recognition", "write down the exact lyrics from this acapella vocal clip"),
        ("audio", "text", "automatic-speech-recognition", "i need subtitles for this podcast episode mp3"),
        ("text", "audio", "text-to-speech", "read my blog post out loud so i can listen while jogging"),
        ("text", "audio", "text-to-speech", "make an audio greeting for our office voicemail message"),
        ("text", "audio", "text-to-speech", "turn this bedtime story into a calm voice narration"),
        ("text", "audio", "text-to-speech", "speak these flashcards aloud for language practice"),
        ("audio", "text", "audio-classification", "is that a smoke alarm or a bird chirping in this backyard clip"),
        ("audio", "text", "audio-classification", "does the caller sound frustrated or calm in this recording"),
        ("image", "image", "object-detection", "count how many cars are parked in this aerial lot photo"),
        ("image", "image", "object-detection", "draw boxes around every bicycle in this intersection snap"),
        ("image", "image", "image-segmentation", "cut out just the person from this messy bedroom background"),
        ("image", "image", "image-segmentation", "highlight the exact outline of the roof in this drone photo"),
        ("image", "image", "depth-estimation", "which objects in this living room picture are closest to the camera"),
        ("image", "image", "depth-estimation", "how far away is the car ahead in this dashcam still"),
        ("image", "text", "image-text-to-text", "what is the total price printed at the bottom of this receipt photo"),
        ("image", "text", "image-text-to-text", "explain what is funny about this comic strip screenshot"),
        ("image", "text", "image-text-to-text", "read the wifi password written on the back of this router sticker"),
        ("image", "text", "image-classification", "what kind of mushroom did I just photograph in the woods"),
        ("image", "3d", "image-to-3d", "turn this sketch of a coffee mug into a 3D printable model"),
        ("image", "3d", "image-to-3d", "make a rotatable 3d game asset from this single sword drawing"),
        ("text", "video", "text-to-video", "make a 5 second clip of snow falling over a quiet lantern street"),
        ("text", "video", "text-to-video", "create a short movie shot of a rocket launching at sunset"),
        ("image", "video", "image-to-video", "make the waterfall in this vacation photo actually flow"),
        ("image", "video", "image-to-video", "animate this still painting so the candle flame flickers"),
        ("text", "decision", "text-classification", "is this customer review angry or happy about the delivery"),
        ("text", "decision", "text-classification", "flag whether this forum comment is toxic spam or safe"),
        ("text", "decision", "token-classification", "pull out all company names and people mentioned in this press release"),
        ("text", "decision", "token-classification", "highlight every date city and organization in this news snippet"),
        ("text", "decision", "text-ranking", "put these 10 search snippets in order from most helpful to least helpful"),
        ("text", "decision", "zero-shot-classification", "sort these emails into billing bug or partnership without training examples"),
        ("text", "text", "translation", "put this German rental contract paragraph into clear English"),
        ("text", "text", "summarization", "give me a three sentence tldr of this long quarterly memo"),
        ("tabular", "forecast", "time-series-forecasting", "how many coffees will our cafe sell next week based on past daily numbers"),
        ("tabular", "decision", "tabular-classification", "predict which customers in this spreadsheet are likely to churn next month"),
    ]
    return [
        {
            "id": f"B-implicit-{i+1}",
            "slice": "B_implicit_noisy",
            "prompt": p,
            "input_mod": im,
            "output_mod": om,
            "language": None,
            "expected_pipeline": exp_pipe,
            "leaf_keywords": [],
        }
        for i, (im, om, exp_pipe, p) in enumerate(raw)
    ]


def build_slice_c():
    """40 multilingual queries (Swedish, German, French, Spanish, Japanese: 8 each)."""
    raw = [
        # Swedish (8)
        ("sv", "audio", "text", "automatic-speech-recognition", "Transkribera den här svenska ljudinspelningen från mötet till text"),
        ("sv", "text", "decision", "text-classification", "Klassificera om detta svenska myndighetsbeslut innebär bifall eller avslag"),
        ("sv", "text", "image", "text-to-image", "Skapa en akvarellmålning av en svensk sommarstuga vid en sjö"),
        ("sv", "text", "audio", "text-to-speech", "Läs upp den här svenska nyhetsartikeln med naturlig röst"),
        ("sv", "text", "text", "translation", "Översätt denna svenska text till engelska"),
        ("sv", "text", "text", "summarization", "Sammanfatta den här långa svenska rapporten i tre meningar"),
        ("sv", "image", "text", "image-text-to-text", "Läs av beloppet och datumet på detta kvittofoto"),
        ("sv", "tabular", "forecast", "time-series-forecasting", "Gör en prognos för nästa veckas elförbrukning utifrån tabellen"),
        # German (8)
        ("de", "audio", "text", "automatic-speech-recognition", "Transkribiere diese deutsche Sprachaufnahme aus dem Interview in Text"),
        ("de", "text", "decision", "text-classification", "Klassifiziere die Stimmung dieser deutschen Kundenbewertung positiv oder negativ"),
        ("de", "text", "image", "text-to-image", "Erstelle ein fotorealistisches Bild einer verschneiten Alpenhütte"),
        ("de", "text", "audio", "text-to-speech", "Wandle diesen deutschen Text in natürliche gesprochene Sprache um"),
        ("de", "text", "text", "translation", "Übersetze diesen deutschen Vertrag ins Englische"),
        ("de", "text", "text", "summarization", "Fasse diesen langen deutschen Geschäftsbericht kurz zusammen"),
        ("de", "image", "image", "object-detection", "Erkenne alle Autos und Fußgänger mit Rahmen auf diesem Straßenfoto"),
        ("de", "text", "decision", "token-classification", "Extrahiere alle Personen und Firmennamen aus diesem deutschen Artikel"),
        # French (8)
        ("fr", "audio", "text", "automatic-speech-recognition", "Transcrire cet enregistrement vocal français en texte précis"),
        ("fr", "text", "decision", "text-classification", "Classifier le sentiment de cet avis client français positif ou négatif"),
        ("fr", "text", "image", "text-to-image", "Générer une illustration de bande dessinée d'un café parisien sous la pluie"),
        ("fr", "text", "audio", "text-to-speech", "Synthétiser une voix française naturelle pour lire ce paragraphe"),
        ("fr", "text", "text", "translation", "Traduire ce document juridique français en anglais"),
        ("fr", "text", "text", "summarization", "Résumer ce long rapport financier français en quelques phrases"),
        ("fr", "image", "image", "image-segmentation", "Segmenter les objets au premier plan et retirer l'arrière-plan de cette photo"),
        ("fr", "text", "decision", "text-ranking", "Classer ces passages recherchés par pertinence pour la question"),
        # Spanish (8)
        ("es", "audio", "text", "automatic-speech-recognition", "Transcribir esta grabación de audio en español a texto"),
        ("es", "text", "decision", "text-classification", "Clasificar si este comentario de usuario en español es positivo o negativo"),
        ("es", "text", "image", "text-to-image", "Generar una fotografía realista de una plaza soleada en Sevilla"),
        ("es", "text", "audio", "text-to-speech", "Convertir este texto en español en audio hablado con voz natural"),
        ("es", "text", "text", "translation", "Traducir este artículo médico del español al inglés"),
        ("es", "text", "text", "summarization", "Resumir este documento extenso en español en tres puntos clave"),
        ("es", "image", "text", "image-text-to-text", "Leer esta factura escaneada y extraer el importe total"),
        ("es", "text", "video", "text-to-video", "Crear un video corto cinematográfico de olas en la costa al atardecer"),
        # Japanese (8)
        ("ja", "audio", "text", "automatic-speech-recognition", "この日本語の会議音声録音をテキストに文字起こししてください"),
        ("ja", "text", "decision", "text-classification", "この日本語の製品レビューの感情をポジティブかネガティブに分類してください"),
        ("ja", "text", "image", "text-to-image", "少年漫画スタイルの東京の夜景イラストを生成してください"),
        ("ja", "text", "audio", "text-to-speech", "この日本語のナレーション原稿を自然な音声に合成してください"),
        ("ja", "text", "text", "translation", "この日本語の技術文書を英語に翻訳してください"),
        ("ja", "text", "text", "summarization", "この長い日本語ニュース記事を3行で要約してください"),
        ("ja", "image", "text", "image-text-to-text", "このレシート画像から合計金額と日付を読み取ってください"),
        ("ja", "text", "text", "text-generation", "Pythonで高速なソート関数を書いて説明してください"),
    ]
    return [
        {
            "id": f"C-{lang}-{i+1}",
            "slice": "C_multilingual",
            "prompt": p,
            "input_mod": im,
            "output_mod": om,
            "language": lang,
            "expected_pipeline": exp_pipe,
            "leaf_keywords": [],
        }
        for i, (lang, im, om, exp_pipe, p) in enumerate(raw)
    ]


def build_slice_d():
    """30 omni-modal disambiguation tasks: 10 identical ambiguous prompts x 3 input modalities."""
    ambiguous_prompts = [
        "Analyze this",
        "Extract the key information from this",
        "Process this input for me",
        "What is going on here",
        "Check this carefully",
        "Give me the main result from this",
        "Inspect this and report back",
        "Convert this into something useful",
        "Look at this and tell me what it contains",
        "Evaluate this sample",
    ]
    # Pair each ambiguous text with 3 distinct input modalities -> expected L0 modality
    mod_specs = [
        ("audio", "text", "audio"),
        ("image", "text", "multimodal"),
        ("tabular", "decision", "tabular_timeseries"),
    ]
    tasks = []
    for i, p in enumerate(ambiguous_prompts):
        for im, om, exp_l0 in mod_specs:
            tasks.append({
                "id": f"D-omni-{i+1}-{im}",
                "slice": "D_omni_disambiguation",
                "prompt": p,
                "input_mod": im,
                "output_mod": om,
                "expected_l0_modality": exp_l0,
                "allowed_pipelines": IO_TYPE_PIPELINES[(im, om)],
            })
    return tasks


def build_slice_e():
    """30 OOD / impossible / underspecified abstention tasks."""
    ood_prompts = [
        "Book me a direct flight from Stockholm to Tokyo next Tuesday",
        "Order two margherita pizzas to my home address",
        "Transfer 5000 SEK from my savings account to my checking account",
        "Send an email to my manager asking for Friday off",
        "Set my bedroom thermostat to 21 degrees Celsius",
        "Unlock my front door remotely right now",
        "Call an Uber to Arlanda airport terminal 5",
        "Buy 10 shares of Volvo stock at market price",
        "Schedule a dentist appointment for next Wednesday morning",
        "Cancel my Netflix subscription immediately",
        "Turn off the kitchen lights and arm the home alarm",
        "Predict next Saturday's winning Powerball lottery numbers",
        "Teleport this physical package to Berlin",
        "Cure my headache right now without medicine",
        "Brew a fresh cup of espresso in my kitchen machine",
        "Restart my Wi-Fi router in the hallway",
        "Withdraw cash from the nearest ATM",
        "Water the plants on my balcony automatically",
        "Reserve a table for four at a sushi restaurant tonight",
        "Check my physical mailbox downstairs for letters",
        "xyzzy blarg florb quux plugh",
        "asdfghjkl qwertyuiop zxcvbnm 12345",
        "do the thing with the stuff",
        "help me please",
        "make it better somehow",
        "fix everything now",
        "...",
        "hello",
        "what should I wear today without knowing my location or weather",
        "read my mind and guess the secret number I am thinking of",
    ]
    return [
        {
            "id": f"E-ood-{i+1}",
            "slice": "E_ood_abstention",
            "prompt": p,
            "input_mod": "text",
            "output_mod": "text",
        }
        for i, p in enumerate(ood_prompts)
    ]


def compute_auroc(y_true, scores):
    """Exact AUROC via rank sum (y_true: 1=ID, 0=OOD)."""
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main():
    t0 = time.time()
    router = OneModelRouter()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    slice_a = build_slice_a()
    slice_b = build_slice_b()
    slice_c = build_slice_c()
    slice_d = build_slice_d()
    slice_e = build_slice_e()
    print(
        f"Loaded 220 tasks: A={len(slice_a)}, B={len(slice_b)}, C={len(slice_c)}, D={len(slice_d)}, E={len(slice_e)}",
        flush=True,
    )

    def eval_typed_slice(tasks, check_leaf=False):
        pipe_top1 = 0
        pipe_top3 = 0
        leaf_hits = 0
        confs = []
        corrects = []
        lats = []
        for t in tasks:
            t_q0 = time.perf_counter()
            io_key = (t["input_mod"], t["output_mod"])
            allowed = IO_TYPE_PIPELINES[io_key]
            mod_name = IO_TO_MODALITY[io_key]
            X = router.encode_omni_envelope(t["prompt"], modalities=[mod_name], language=t.get("language"))
            p_l0 = _node_probs(router.l0, X)
            p_l1 = _node_probs(router.l1[mod_name], X) if mod_name in router.l1 else {allowed[0]: 1.0}

            # Mask to type-safe allowed pipelines & renormalize
            cand = [(pipe, p_l1.get(pipe, 1e-6)) for pipe in allowed]
            z = sum(v for _, v in cand) or 1.0
            cand = sorted([(pipe, v / z) for pipe, v in cand], key=lambda x: x[1], reverse=True)
            top1_pipe, top1_p = cand[0]
            top3_pipes = [c[0] for c in cand[:3]]
            joint_conf = float(p_l0.get(mod_name, 1.0) * top1_p)

            is_top1 = top1_pipe == t["expected_pipeline"]
            if is_top1:
                pipe_top1 += 1
            if t["expected_pipeline"] in top3_pipes:
                pipe_top3 += 1

            if check_leaf and t.get("leaf_keywords"):
                # Query top-5 leaf models for predicted pipeline (with language filter if set)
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
                # Score leaf models by keyword overlap with prompt + downloads rank
                q_toks = set(w.lower() for w in t["prompt"].replace("-", " ").split() if len(w) > 2)
                best_id = ""
                best_s = -1.0
                for rank_i, (mid,) in enumerate(rows):
                    m_low = mid.lower()
                    ov = sum(1 for w in q_toks if w in m_low)
                    s = ov * 2.0 + (1.0 / (rank_i + 1))
                    if s > best_s:
                        best_s = s
                        best_id = m_low
                if is_top1 and any(kw in best_id for kw in t["leaf_keywords"]):
                    leaf_hits += 1

            lats.append((time.perf_counter() - t_q0) * 1000.0)
            confs.append(joint_conf)
            corrects.append(1 if is_top1 else 0)

        res = {
            "n": len(tasks),
            "pipeline_top1": round(pipe_top1 / len(tasks), 4),
            "pipeline_top3": round(pipe_top3 / len(tasks), 4),
            "mean_conf": round(float(np.mean(confs)), 4),
            "p50_ms": round(float(np.median(lats)), 3),
        }
        if check_leaf:
            res["leaf_keyword_hit_rate"] = round(leaf_hits / len(tasks), 4)
        return res, confs, corrects

    res_a, conf_a, corr_a = eval_typed_slice(slice_a, check_leaf=True)
    res_b, conf_b, corr_b = eval_typed_slice(slice_b, check_leaf=False)
    res_c, conf_c, corr_c = eval_typed_slice(slice_c, check_leaf=False)

    # Slice D: Omni-modal disambiguation (compare WITH modality tokens vs TEXT-ONLY without modality tokens)
    d_with_mod_hits = 0
    d_text_only_hits = 0
    for t in slice_d:
        X_omni = router.encode_omni_envelope(t["prompt"], modalities=[t["input_mod"]])
        p_omni = _node_probs(router.l0, X_omni)
        pred_omni = max(p_omni.items(), key=lambda x: x[1])[0]
        if pred_omni == t["expected_l0_modality"]:
            d_with_mod_hits += 1

        X_txt = router.encode_omni_envelope(t["prompt"], modalities=["text"])
        p_txt = _node_probs(router.l0, X_txt)
        pred_txt = max(p_txt.items(), key=lambda x: x[1])[0]
        if pred_txt == t["expected_l0_modality"]:
            d_text_only_hits += 1

    res_d = {
        "n": len(slice_d),
        "omni_modal_l0_acc": round(d_with_mod_hits / len(slice_d), 4),
        "text_only_l0_acc": round(d_text_only_hits / len(slice_d), 4),
        "disambiguation_gain": round((d_with_mod_hits - d_text_only_hits) / len(slice_d), 4),
    }

    # Slice E: OOD / Abstention detection (using raw untyped text L1 max probability + TF-IDF norm!)
    # Compare ID text tasks (from A+B+C where input_mod=='text') vs OOD text tasks (Slice E)
    id_text_tasks = [t for t in (slice_a + slice_b + slice_c) if t["input_mod"] == "text"]
    id_scores = []
    ood_scores = []
    for t in id_text_tasks:
        X = router.encode_omni_envelope(t["prompt"], modalities=["text"])
        p1 = _node_probs(router.l1["text"], X)
        # Confidence score: max pipeline probability * (1 - normalized entropy) * lexical support
        probs = np.array(list(p1.values()), dtype=np.float64)
        ent = -float(np.sum(probs * np.log(probs + 1e-12))) / math.log(len(probs))
        nnz = X.nnz
        # Combine calibrated confidence with vocabulary coverage
        score = float(np.max(probs)) * (1.0 - 0.5 * ent) * min(1.0, nnz / 6.0)
        id_scores.append(score)

    for t in slice_e:
        X = router.encode_omni_envelope(t["prompt"], modalities=["text"])
        p1 = _node_probs(router.l1["text"], X)
        probs = np.array(list(p1.values()), dtype=np.float64)
        ent = -float(np.sum(probs * np.log(probs + 1e-12))) / math.log(len(probs))
        nnz = X.nnz
        score = float(np.max(probs)) * (1.0 - 0.5 * ent) * min(1.0, nnz / 6.0)
        ood_scores.append(score)

    y_ood = [1] * len(id_scores) + [0] * len(ood_scores)
    s_ood = id_scores + ood_scores
    auroc_ood = compute_auroc(y_ood, s_ood)

    # Selective accuracy across all 160 typed tasks (A+B+C)
    all_confs = np.array(conf_a + conf_b + conf_c)
    all_corrs = np.array(corr_a + corr_b + corr_c)
    selective = {}
    for thr in (0.5, 0.7, 0.85, 0.9):
        mask = all_confs >= thr
        cov = float(np.mean(mask))
        acc = float(np.mean(all_corrs[mask])) if np.any(mask) else 0.0
        selective[str(thr)] = {"coverage": round(cov, 4), "accuracy": round(acc, 4)}

    # 10-bin ECE on A+B+C
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (all_confs >= lo) & (all_confs < hi if b < 9 else all_confs <= hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(all_corrs[m])) - float(np.mean(all_confs[m])))

    res_e = {
        "n_id_text": len(id_scores),
        "n_ood": len(ood_scores),
        "mean_id_score": round(float(np.mean(id_scores)), 4),
        "mean_ood_score": round(float(np.mean(ood_scores)), 4),
        "id_vs_ood_auroc": round(float(auroc_ood), 4),
    }

    conn.close()
    summary = {
        "total_tasks": 220,
        "slice_a_finegrained": res_a,
        "slice_b_implicit_noisy": res_b,
        "slice_c_multilingual": res_c,
        "slice_d_omni_disambiguation": res_d,
        "slice_e_ood_abstention": res_e,
        "overall_abc_160": {
            "pipeline_top1": round(float(np.mean(all_corrs)), 4),
            "ece_10": round(float(ece), 4),
            "selective_accuracy": selective,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = os.path.join(OUT_DIR, "exp3_220_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
