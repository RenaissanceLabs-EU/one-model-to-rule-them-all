#!/usr/bin/env python3
"""Experiment 4: End-to-End Downstream Execution Benchmark (Routed Specialist vs Monolithic Generalist vs Oracle).

Executes 80 real verifiable tasks across 4 distinct Hugging Face Hub pipelines on Apple Silicon:
  1. text-ranking (20 queries x 4 passages)       -> Specialist: all-MiniLM-L6-v2 (22.7M)
  2. sentence-similarity (20 multilingual pairs)  -> Specialist: paraphrase-multilingual-MiniLM-L12-v2 (117.7M)
  3. zero-shot-classification (20 domain items)   -> Specialist: paraphrase-multilingual-MiniLM-L12-v2 (117.7M)
  4. text-generation (20 verifiable math/code Qs) -> Specialist: Qwen/Qwen3-0.6B (596M)

Compares three systems end-to-end (including routing latency in Routed):
  - Monolithic Generalist: Qwen/Qwen3-0.6B (596M) handles all 80 tasks
  - Routed Specialist:     One-Model Hybrid Router -> Top-1 specialist executed live
  - Oracle Specialist:     Ground-truth specialist (upper bound -> exact Routing Regret = Oracle - Routed)
"""
import json
import os
import re
import sys
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/Users/birger/RenaissanceLabs/one-model-router")
from one_model_sdk import OneModelRouter, _node_probs
from eval_finegrained import IO_TYPE_PIPELINES, IO_TO_MODALITY
from exp2_baselines import PIPELINE_DESCRIPTIONS, softmax

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"

SPECIALIST_PARAMS_M = {
    "text-ranking": 22.7,             # sentence-transformers/all-MiniLM-L6-v2
    "sentence-similarity": 117.7,     # sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    "zero-shot-classification": 117.7,# sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    "text-generation": 596.0,         # Qwen/Qwen3-0.6B
}


def build_tasks():
    # 1. text-ranking (20 queries, 4 candidate passages each, gold index 0..3)
    ranking_raw = [
        ("How does Lean 4 prevent sorry or user axioms from cheating a proof?",
         ["Lean 4 kernel replay verifies the theorem type and checks that only propext, Classical.choice, and Quot.sound are used.",
          "Python virtual environments isolate pip packages into separate project directories.",
          "PostgreSQL uses MVCC to allow concurrent readers and writers without locking tables.",
          "Sourdough bread fermentation depends on ambient temperature and hydration ratio."], 0),
        ("Why does hierarchical routing scale as O(log N) instead of O(N)?",
         ["Solar panels convert photovoltaic photons into direct current electricity.",
          "By partitioning N models into a balanced tree of branching factor b, each query evaluates O(b log_b N) nodes instead of all N.",
          "Git rebase replays local commits onto the tip of a new upstream branch.",
          "Nordic winter tires use softer rubber compounds to maintain traction on ice."], 1),
        ("What causes expected calibration error (ECE) to be high in overconfident classifiers?",
         ["Overconfident models assign 95% probability to predictions that are only right 60% of the time, creating a large gap between confidence and accuracy.",
          "HTTP/3 runs over QUIC instead of TCP to reduce connection handshake latency.",
          "Photosynthesis takes place inside chloroplasts using chlorophyll pigments.",
          "Stockholm archipelago consists of roughly 30,000 islands and skerries."], 0),
        ("How do Swedish administrative agencies record appeal decisions?",
         ["Bluetooth Low Energy advertises short packets on three primary channels.",
          "A balanced binary search tree maintains O(log n) lookup depth via rotations.",
          "Swedish agencies issue structured legal decisions with outcomes such as bifall, avslag, or delvis bifall citing statutory paragraphs.",
          "Espresso extraction typically runs at 9 bars of pressure for 25 to 30 seconds."], 2),
        ("What is the purpose of temperature scaling in post-hoc calibration?",
         ["Kubernetes schedules containerized workloads across worker nodes using a control plane.",
          "Dividing logits by a learned scalar T > 0 softens or sharpens probabilities without changing the top-1 argmax prediction.",
          "Acoustic guitars amplify string vibrations through a hollow wooden soundboard.",
          "The Baltic Sea is a brackish inland sea bordered by Sweden, Finland, and the Baltic states."], 1),
        ("How does a B-tree composite index speed up top-K queries in SQLite?",
         ["A composite index on (pipeline_tag, downloads DESC) lets SQLite seek directly to the bucket and read the first K rows in O(log N) time.",
          "Mitochondria generate ATP through oxidative phosphorylation in eukaryotic cells.",
          "Markdown tables use pipe characters and hyphens to align columns.",
          "Cross-country skiing wax is selected based on snow crystal temperature."], 0),
        ("What is the difference between precision and recall in binary classification?",
         ["Docker layers cache filesystem diffs from each RUN instruction in a Dockerfile.",
          "Precision is the fraction of predicted positives that are truly positive, while recall is the fraction of actual positives that were detected.",
          "Oil paint dries through oxidation rather than water evaporation.",
          "Electric vehicles recover kinetic energy during deceleration via regenerative braking."], 1),
        ("How does LoRA reduce memory during fine-tuning of large language models?",
         ["Coffee beans are roasted at temperatures between 180 and 230 degrees Celsius.",
          "TCP congestion control adjusts the sending window using slow start and congestion avoidance.",
          "LoRA freezes pretrained weights and injects trainable low-rank matrices A and B, drastically reducing optimizer state memory.",
          "The Nobel Prize in Physics is awarded annually by the Royal Swedish Academy of Sciences."], 2),
        ("Why do agentic coding benchmarks use isolated containers with allow_internet=false?",
         ["Disabling network access prevents agents from searching for ground-truth answers online and ensures reproducible offline verification.",
          "Bananas are botanically classified as berries rather than drupes.",
          "SVG graphics describe vector shapes using XML coordinates.",
          "Tectonic plates move several centimeters per year driven by mantle convection."], 0),
        ("What is the role of beam search in hierarchical classification?",
         ["Passing the top-k branches from level L to level L+1 allows downstream nodes to recover when the top-1 parent decision is uncertain.",
          "Stainless steel resists corrosion because chromium forms a passive oxide film.",
          "YAML uses indentation rather than braces to represent nested mappings.",
          "Migratory birds navigate using Earth's magnetic field and star patterns."], 0),
        ("How does TF-IDF weight terms in a document corpus?",
         ["TF-IDF multiplies term frequency by inverse document frequency, downweighting common words that appear across many documents.",
          "Lithium-ion batteries shuttle lithium ions between the cathode and anode during charging.",
          "The Treaty of Westphalia was signed in 1648.",
          "Oat milk is produced by blending soaked oats with water and straining the solids."], 0),
        ("What makes a theorem vacuous in formal verification?",
         ["JPEG compression uses discrete cosine transforms to discard high-frequency visual detail.",
          "A theorem is vacuous when its hypotheses are mutually contradictory and entail False, making any conclusion trivially provable.",
          "Wind turbines convert aerodynamic lift on rotor blades into rotational torque.",
          "Swedish fika is a social coffee break typically accompanied by cinnamon buns."], 1),
        ("How does cosine similarity compare two normalized embedding vectors?",
         ["For unit-normalized vectors, cosine similarity reduces to their inner dot product, ranging from -1 to +1.",
          "Baking soda reacts with acidic ingredients to release carbon dioxide bubbles.",
          "Submarines adjust buoyancy by filling or emptying ballast tanks with seawater.",
          "SSH keys authenticate users via asymmetric public-key cryptography."], 0),
        ("What is a dead-loop or repetition stall in an LLM agent trace?",
         ["A repetition stall occurs when an agent repeatedly invokes the exact same tool call and receives unchanged observations without making progress.",
          "Graphite is an allotrope of carbon arranged in hexagonal sheets.",
          "Fiber-optic cables transmit data using total internal reflection of light pulses.",
          "Origami folds a flat square sheet of paper into three-dimensional sculptures."], 0),
        ("How does quantization to 4-bit weights accelerate local LLM inference?",
         ["4-bit quantization shrinks model weight memory by ~4x, reducing memory-bandwidth bottlenecks during autoregressive token generation.",
          "Volcanic basalt forms when low-viscosity lava cools rapidly at the surface.",
          "Chess grandmasters study endgame tablebases to play optimal moves.",
          "Greenhouse gases trap outgoing infrared radiation in the atmosphere."], 0),
        ("What is selective prediction with a confidence threshold?",
         ["Selective prediction abstains on low-confidence inputs and only emits answers when calibrated confidence exceeds a threshold, trading coverage for higher accuracy.",
          "Bicycles stay upright through gyroscopic and caster trail steering effects.",
          "DNA double helices pair adenine with thymine and cytosine with guanine.",
          "Cast iron skillets retain heat well due to their high thermal mass."], 0),
        ("Why do multilingual sentence encoders outperform English TF-IDF on Swedish and Japanese prompts?",
         ["Multilingual encoders map semantically equivalent phrases across languages into a shared vector space, whereas English TF-IDF suffers out-of-vocabulary misses.",
          "Glaciers carve U-shaped valleys over thousands of years of slow ice flow.",
          "Ceramic kilns fire stoneware clay at temperatures above 1200 degrees Celsius.",
          "HTML5 canvas renders 2D graphics via a JavaScript drawing API."], 0),
        ("What is the purpose of a held-out evaluation split with disjoint seeds?",
         ["Holding out disjoint seeds prevents data leakage from training examples and measures genuine generalization rather than memorization.",
          "Honey resists spoilage because of its low water activity and natural acidity.",
          "Barometers measure atmospheric pressure to forecast approaching storms.",
          "Acoustic pianos strike steel strings with felt-covered hammers."], 0),
        ("How does an omni-modal router disambiguate identical text like 'analyze this'?",
         ["It fuses explicit input modality tokens (audio, image, table, text) with the prompt so the top-level gate selects the matching modality branch.",
          "Maple syrup is made by boiling sap tapped from sugar maple trees in spring.",
          "GPS satellites broadcast atomic clock timestamps to compute receiver position.",
          "Wool fibers trap air pockets that provide natural thermal insulation."], 0),
        ("What is zero-retrain leaf insertion in a hierarchical model catalog?",
         ["New models released on the Hub can be inserted directly into existing L4 leaf buckets in milliseconds without retraining upper L0-L2 routing layers.",
          "Coral reefs build calcium carbonate skeletons in warm shallow tropical seas.",
          "Browsers parse CSS selectors from right to left to match DOM elements.",
          "Cinnamon bark is harvested from the inner bark of Cinnamomum trees."], 0),
    ]

    # 2. sentence-similarity (20 multilingual EN <-> SV/DE/FR/ES/JA exact meaning match out of 4)
    sim_raw = [
        ("The train to Gothenburg departs at seven in the morning.",
         ["Tåget till Göteborg avgår klockan sju på morgonen.",
          "Vädret i Malmö blir regnigt under hela helgen.",
          "Jag köpte färska äpplen på torget i morse.",
          "Biblioteket stänger klockan åtta på fredagar."], 0),
        ("Please classify whether this appeal was approved or rejected.",
         ["Vänligen klassificera om detta överklagande beviljades eller avslogs.",
          "Katten sover på den varma mattan vid fönstret.",
          "Vi planerar att resa till fjällen i februari.",
          "Boken handlar om svensk arkitektur under 1900-talet."], 0),
        ("The solar power plant produced record electricity this summer.",
         ["Der Zug hat heute zwanzig Minuten Verspätung.",
          "Das Solarkraftwerk erzeugte diesen Sommer Rekordstrom.",
          "Ich trinke morgens gern eine Tasse schwarzen Kaffee.",
          "Die Kinder spielen nach der Schule im Park."], 1),
        ("We need to reduce hospital waiting times for urgent surgery.",
         ["Wir müssen die Wartezeiten im Krankenhaus für dringende Operationen verkürzen.",
          "Das Museum öffnet dienstags um zehn Uhr.",
          "Der Hund läuft fröhlich über die grüne Wiese.",
          "Morgen backen wir einen warmen Apfelkuchen."], 0),
        ("The court upheld the environmental permit with strict noise limits.",
         ["Le restaurant propose un menu végétarien délicieux.",
          "Le tribunal a confirmé le permis environnemental avec des limites de bruit strictes.",
          "Il neige doucement sur les montagnes ce matin.",
          "Mon frère apprend à jouer de la guitare classique."], 1),
        ("Artificial intelligence helps doctors detect tumors earlier in scans.",
         ["L'intelligence artificielle aide les médecins à détecter les tumeurs plus tôt sur les scanners.",
          "Le boulanger prépare des croissants chauds chaque matin.",
          "Nous avons visité un petit village près de la mer.",
          "Le film commence à vingt heures au cinéma."], 0),
        ("The startup raised five million euros to expand across Europe.",
         ["La empresa emergente recaudó cinco millones de euros para expandirse por Europa.",
          "El perro duerme tranquilamente debajo de la mesa.",
          "Mañana vamos a cocinar paella para toda la familia.",
          "El concierto de jazz terminó pasada la medianoche."], 0),
        ("Heavy rainfall caused flooding along the coastal highway.",
         ["Me gusta leer novelas históricas los domingos.",
          "Las fuertes lluvias provocaron inundaciones a lo largo de la carretera costera.",
          "El café colombiano tiene un aroma muy intenso.",
          "Los estudiantes celebraron su graduación en la plaza."], 1),
        ("The battery lasts twelve hours on a single charge.",
         ["このバッテリーは1回の充電で12時間持続します。",
          "明日の東京は晴れ時々曇りの予報です。",
          "公園の桜が満開になってとても綺麗です。",
          "駅前のパン屋で焼きたてのパンを買いました。"], 0),
        ("Please summarize this quarterly financial report in three bullet points.",
         ["昨日、友達と一緒にラーメンを食べに行きました。",
          "この四半期財務報告書を3つの箇条書きで要約してください。",
          "新しい靴を履いて海辺を散歩しました。",
          "図書館で古い地図の本を借りました。"], 1),
        ("All software dependencies must be audited for permissive open licenses.",
         ["Alla mjukvaruberoenden måste granskas för tillåtande öppna licenser.",
          "Kaffet i köket är nybryggt och varmt.",
          "Sommaren i norra Sverige har ljusa nätter.",
          "Min cykel behöver en ny kedja innan våren."], 0),
        ("The satellite captured clear images of melting Arctic sea ice.",
         ["Der Satellit nahm klare Bilder vom schmelzenden arktischen Meereis auf.",
          "Das Konzert in der Philharmonie war ausverkauft.",
          "Im Garten blühen die roten Tulpen sehr schön.",
          "Er fährt jeden Tag mit dem Fahrrad zur Arbeit."], 0),
        ("Customers can cancel their subscription online at any time.",
         ["Les clients peuvent annuler leur abonnement en ligne à tout moment.",
          "La mer était calme et bleue tout l'après-midi.",
          "J'ai perdu mes clés dans le parc hier soir.",
          "Le musée d'art moderne expose de nouvelles sculptures."], 0),
        ("The new bridge cuts commuting time between the two cities in half.",
         ["El nuevo puente reduce a la mitad el tiempo de viaje entre las dos ciudades.",
          "Las naranjas de Valencia son muy dulces en invierno.",
          "Mi hermana estudia biología marina en la universidad.",
          "El gato saltó sobre el muro del jardín."], 0),
        ("Voice recognition accuracy improved significantly in noisy environments.",
         ["騒がしい環境での音声認識の精度が大幅に向上しました。",
          "今週末は家族で温泉旅行に行く予定です。",
          "青い空に白い雲がゆっくり流れています。",
          "手作りのチョコレートケーキがとても美味しかったです。"], 0),
        ("The municipal council approved funding for three new bike lanes.",
         ["Kommunfullmäktige godkände finansiering för tre nya cykelbanor.",
          "Snön föll tungt över taken under natten.",
          "Vi åt nybakade kanelbullar till eftermiddagskaffet.",
          "Båten lade till vid bryggan strax före solnedgången."], 0),
        ("Encrypted backups are stored automatically every night at midnight.",
         ["Verschlüsselte Backups werden jede Nacht um Mitternacht automatisch gespeichert.",
          "Die Katze beobachtet die Vögel vom Balkon aus.",
          "Am Sonntag wandern wir durch den Schwarzwald.",
          "Der Käsekuchen schmeckt mit frischen Beeren am besten."], 0),
        ("The vaccine trial demonstrated strong protection with mild side effects.",
         ["L'essai vaccinal a démontré une forte protection avec des effets secondaires légers.",
          "Le train de nuit traverse les Alpes en hiver.",
          "Elle lit un journal français tous les matins.",
          "Les enfants ont construit un grand château de sable."], 0),
        ("Renewable wind energy supplied half of the country's power today.",
         ["La energía eólica renovable suministró hoy la mitad de la electricidad del país.",
          "El museo cierra sus puertas los lunes por la tarde.",
          "Compramos entradas para el partido de fútbol del sábado.",
          "El pan recién horneado huele maravillosamente."], 0),
        ("Clean training data matters more than raw parameter count.",
         ["クリーンな学習データは単なるパラメータ数よりも重要です。",
          "夏休みに京都のお寺をたくさん巡りました。",
          "温かい緑茶を飲みながら本を読んでいます。",
          "夕焼け空がオレンジ色に染まっていました。"], 0),
    ]

    # 3. zero-shot-classification (20 real domain texts into 4 labels: finance, medical, legal, software)
    zsc_labels = ["finance and investing", "medical and healthcare", "legal and regulation", "software engineering"]
    zsc_raw = [
        ("Quarterly operating margins expanded 240 bps on stronger recurring revenue and lower debt servicing costs.", 0),
        ("The patient presented with acute dyspnea, bilateral crackles, and elevated troponin levels in the ER.", 1),
        ("Pursuant to Chapter 4 Section 12 of the Administrative Procedure Act, the appeal is hereby dismissed.", 2),
        ("Fixed a race condition in the async worker pool by replacing the shared dict with an atomic queue.", 3),
        ("Central bank officials signaled a 25 basis point rate cut amid cooling core inflation.", 0),
        ("Phase III randomized trial showed a 38% reduction in progression-free survival hazard ratio.", 1),
        ("The contracting authority breached public procurement transparency rules by altering award weights post-bid.", 2),
        ("Refactored the SQLite query planner to use a covering composite B-tree index, cutting p99 latency 100x.", 3),
        ("Shareholders approved the $1.4B stock buyback program and raised the annual dividend yield.", 0),
        ("MRI imaging revealed a benign meniscal tear requiring arthroscopic physical therapy rather than surgery.", 1),
        ("Under GDPR Article 17, the data controller must erase personal records without undue delay.", 2),
        ("Added unit tests for edge-case UTF-8 decoding and pinned all transitive dependencies in uv.lock.", 3),
        ("Bond yields fell sharply after weaker-than-expected payroll numbers boosted demand for treasuries.", 0),
        ("Administer 500mg amoxicillin orally every eight hours for seven days and monitor for allergic rash.", 1),
        ("The Supreme Administrative Court granted leave to appeal regarding the municipal zoning permit.", 2),
        ("Container image size dropped from 1.8 GB to 140 MB after switching to a multi-stage python:3.12-slim build.", 3),
        ("Venture capital deal volume rebounded in Q3 led by infrastructure and energy storage funds.", 0),
        ("HbA1c decreased from 8.4% to 6.7% following twelve weeks of GLP-1 receptor agonist therapy.", 1),
        ("The plaintiff failed to establish causation under tort liability standards within the statutory limitation period.", 2),
        ("Implemented exponential backoff with jitter in the HTTP retry middleware to prevent thundering herds.", 3),
    ]

    # 4. text-generation (20 verifiable exact-answer math/code questions)
    gen_raw = [
        ("What is 17 * 23? Reply with ONLY the integer.", "391"),
        ("What is 144 / 12? Reply with ONLY the integer.", "12"),
        ("What is 2^10? Reply with ONLY the integer.", "1024"),
        ("What is 85 + 47? Reply with ONLY the integer.", "132"),
        ("What is 1000 - 375? Reply with ONLY the integer.", "625"),
        ("In Python, what does len('hello') return? Reply with ONLY the integer.", "5"),
        ("What is the 7th Fibonacci number (starting 1, 1, 2, 3, 5, 8, ...)? Reply with ONLY the integer.", "13"),
        ("What is 15% of 200? Reply with ONLY the integer.", "30"),
        ("What is 9 * 9 + 19? Reply with ONLY the integer.", "100"),
        ("What is the remainder when 29 is divided by 6? Reply with ONLY the integer.", "5"),
        ("In Python, what is 13 // 4? Reply with ONLY the integer.", "3"),
        ("What is 3^4? Reply with ONLY the integer.", "81"),
        ("What is the sum of integers from 1 to 10? Reply with ONLY the integer.", "55"),
        ("What is 250 * 4? Reply with ONLY the integer.", "1000"),
        ("If x + 14 = 31, what is x? Reply with ONLY the integer.", "17"),
        ("What is the square root of 225? Reply with ONLY the integer.", "15"),
        ("In Python, what is len([10, 20, 30, 40])? Reply with ONLY the integer.", "4"),
        ("What is 7! / 6! ? Reply with ONLY the integer.", "7"),
        ("What is 64 / 8 + 12? Reply with ONLY the integer.", "20"),
        ("What is 19 + 28 + 3? Reply with ONLY the integer.", "50"),
    ]

    tasks = []
    for i, (q, cands, gold) in enumerate(ranking_raw):
        tasks.append({
            "id": f"rank-{i+1}",
            "pipeline": "text-ranking",
            "input_mod": "text",
            "output_mod": "decision",
            "router_prompt": f"Rerank candidate passages by relevance to the query: {q}",
            "query": q,
            "candidates": cands,
            "gold": gold,
        })
    for i, (q, cands, gold) in enumerate(sim_raw):
        tasks.append({
            "id": f"sim-{i+1}",
            "pipeline": "sentence-similarity",
            "input_mod": "text",
            "output_mod": "text",
            "router_prompt": f"Find the most semantically similar translated sentence for: {q}",
            "query": q,
            "candidates": cands,
            "gold": gold,
        })
    for i, (txt, gold) in enumerate(zsc_raw):
        tasks.append({
            "id": f"zsc-{i+1}",
            "pipeline": "zero-shot-classification",
            "input_mod": "text",
            "output_mod": "decision",
            "router_prompt": f"Zero-shot classify this text into unseen custom categories (finance, medical, legal, software): {txt}",
            "query": txt,
            "candidates": zsc_labels,
            "gold": gold,
        })
    for i, (q, gold) in enumerate(gen_raw):
        tasks.append({
            "id": f"gen-{i+1}",
            "pipeline": "text-generation",
            "input_mod": "text",
            "output_mod": "text",
            "router_prompt": f"Generate the answer to this math or Python code question: {q}",
            "query": q,
            "candidates": [],
            "gold": gold,
        })
    return tasks


def qwen_generate(tok, mdl, device, sys_msg, user_msg, max_new_tokens=16):
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to(device)
    ts = time.perf_counter()
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    lat_ms = (time.perf_counter() - ts) * 1000.0
    ans = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return ans, lat_ms


def run_monolithic_qwen(tok, mdl, device, t):
    if t["pipeline"] in ("text-ranking", "sentence-similarity", "zero-shot-classification"):
        opts = "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(t["candidates"]))
        if t["pipeline"] == "text-ranking":
            um = f"Query: {t['query']}\nPassages:\n{opts}\nWhich letter (A, B, C, or D) best answers the query? Reply with ONE letter only."
        elif t["pipeline"] == "sentence-similarity":
            um = f"Sentence: {t['query']}\nOptions:\n{opts}\nWhich letter (A, B, C, or D) has the same meaning? Reply with ONE letter only."
        else:
            um = f"Text: {t['query']}\nCategories:\n{opts}\nWhich letter (A, B, C, or D) best classifies the text? Reply with ONE letter only."
        ans, lms = qwen_generate(tok, mdl, device, "Reply with a single capital letter: A, B, C, or D.", um, max_new_tokens=6)
        m = re.search(r"\b([A-D])\b", ans.upper())
        pred = ord(m.group(1)) - 65 if m else (ord(ans[0].upper()) - 65 if ans and ans[0].upper() in "ABCD" else -1)
        return (1 if pred == t["gold"] else 0), lms
    else:
        ans, lms = qwen_generate(tok, mdl, device, "Solve accurately and reply with ONLY the final integer.", t["query"], max_new_tokens=16)
        nums = re.findall(r"-?\d+", ans)
        ok = 1 if (nums and nums[-1] == str(t["gold"])) else 0
        return ok, lms


def run_specialist(pred_pipe, enc_en, enc_multi, tok, mdl, device, t):
    """Execute the routed specialist model for pred_pipe."""
    ts = time.perf_counter()
    if pred_pipe == "text-ranking" and t["candidates"]:
        qe = enc_en.encode([t["query"]], normalize_embeddings=True)[0]
        ce = enc_en.encode(t["candidates"], normalize_embeddings=True)
        pred = int(np.argmax(ce @ qe))
        return (1 if pred == t["gold"] else 0), (time.perf_counter() - ts) * 1000.0, SPECIALIST_PARAMS_M["text-ranking"]
    elif pred_pipe in ("sentence-similarity", "zero-shot-classification", "text-classification") and t["candidates"]:
        qe = enc_multi.encode([t["query"]], normalize_embeddings=True)[0]
        ce = enc_multi.encode(t["candidates"], normalize_embeddings=True)
        pred = int(np.argmax(ce @ qe))
        return (1 if pred == t["gold"] else 0), (time.perf_counter() - ts) * 1000.0, SPECIALIST_PARAMS_M["sentence-similarity"]
    else:
        # Fallback / routed to generative LLM
        ok, lms = run_monolithic_qwen(tok, mdl, device, t)
        return ok, lms, SPECIALIST_PARAMS_M["text-generation"]


def main():
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading specialists & monolithic generalist on {device}...", flush=True)
    router = OneModelRouter()
    enc_en = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    enc_multi = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B",
        dtype=torch.float16 if device == "mps" else torch.float32,
        local_files_only=True,
    ).to(device)
    mdl.eval()

    pipe_names = sorted(PIPELINE_DESCRIPTIONS.keys())
    pipe_descs = [f"{p.replace('-', ' ')}: {PIPELINE_DESCRIPTIONS[p]}" for p in pipe_names]
    pipe_embs = enc_multi.encode(pipe_descs, normalize_embeddings=True)
    pipe_to_emb = {p: pipe_embs[i] for i, p in enumerate(pipe_names)}

    tasks = build_tasks()
    per_pipe = {p: {"n": 0, "mono_ok": 0, "routed_ok": 0, "oracle_ok": 0, "route_ok": 0,
                    "mono_ms": [], "routed_ms": [], "oracle_ms": [], "routed_params_m": []}
                for p in SPECIALIST_PARAMS_M}

    for idx, t in enumerate(tasks):
        p = t["pipeline"]
        per_pipe[p]["n"] += 1

        # 1. Monolithic Generalist (Qwen3-0.6B)
        m_ok, m_ms = run_monolithic_qwen(tok, mdl, device, t)
        per_pipe[p]["mono_ok"] += m_ok
        per_pipe[p]["mono_ms"].append(m_ms)

        # 2. Route via One-Model Hybrid Router (Gate-0 + Hierarchy + Multilingual Dense)
        tr0 = time.perf_counter()
        io_key = (t["input_mod"], t["output_mod"])
        allowed = IO_TYPE_PIPELINES[io_key]
        mod_name = IO_TO_MODALITY[io_key]
        X = router.encode_omni_envelope(t["router_prompt"], modalities=[mod_name])
        p_l1 = _node_probs(router.l1[mod_name], X)
        h_raw = {cp: p_l1.get(cp, 1e-6) for cp in allowed}
        hz = sum(h_raw.values()) or 1.0
        h_probs = {cp: v / hz for cp, v in h_raw.items()}
        q_emb = enc_multi.encode([t["router_prompt"]], normalize_embeddings=True)[0]
        d_raw = np.array([float(np.dot(q_emb, pipe_to_emb[cp])) for cp in allowed])
        d_probs = {cp: float(v) for cp, v in zip(allowed, softmax(d_raw * 10.0))}
        fused = {cp: 0.25 * h_probs[cp] + 0.75 * d_probs[cp] for cp in allowed}
        pred_pipe = max(fused.items(), key=lambda x: x[1])[0]
        route_ms = (time.perf_counter() - tr0) * 1000.0
        per_pipe[p]["route_ok"] += int(pred_pipe == p)

        # Execute Routed Specialist
        r_ok, r_exec_ms, r_params = run_specialist(pred_pipe, enc_en, enc_multi, tok, mdl, device, t)
        per_pipe[p]["routed_ok"] += r_ok
        per_pipe[p]["routed_ms"].append(route_ms + r_exec_ms)
        per_pipe[p]["routed_params_m"].append(r_params)

        # 3. Oracle Specialist (ground-truth pipeline)
        if pred_pipe == p:
            o_ok, o_ms = r_ok, r_exec_ms
        else:
            o_ok, o_ms, _ = run_specialist(p, enc_en, enc_multi, tok, mdl, device, t)
        per_pipe[p]["oracle_ok"] += o_ok
        per_pipe[p]["oracle_ms"].append(o_ms)

        if (idx + 1) % 20 == 0:
            print(f"  Completed {idx+1}/80 ({p}: mono={per_pipe[p]['mono_ok']}/20, routed={per_pipe[p]['routed_ok']}/20, oracle={per_pipe[p]['oracle_ok']}/20, route_acc={per_pipe[p]['route_ok']}/20)", flush=True)

    summary_pipes = {}
    tot_n = tot_mono = tot_routed = tot_oracle = tot_route = 0
    all_mono_ms, all_routed_ms, all_oracle_ms, all_r_params = [], [], [], []
    for p, d in per_pipe.items():
        tot_n += d["n"]
        tot_mono += d["mono_ok"]
        tot_routed += d["routed_ok"]
        tot_oracle += d["oracle_ok"]
        tot_route += d["route_ok"]
        all_mono_ms.extend(d["mono_ms"])
        all_routed_ms.extend(d["routed_ms"])
        all_oracle_ms.extend(d["oracle_ms"])
        all_r_params.extend(d["routed_params_m"])
        summary_pipes[p] = {
            "n": d["n"],
            "router_top1": round(d["route_ok"] / d["n"], 4),
            "monolithic_acc": round(d["mono_ok"] / d["n"], 4),
            "routed_acc": round(d["routed_ok"] / d["n"], 4),
            "oracle_acc": round(d["oracle_ok"] / d["n"], 4),
            "routing_regret": round((d["oracle_ok"] - d["routed_ok"]) / d["n"], 4),
            "monolithic_p50_ms": round(float(np.median(d["mono_ms"])), 2),
            "routed_p50_ms": round(float(np.median(d["routed_ms"])), 2),
            "mean_routed_params_m": round(float(np.mean(d["routed_params_m"])), 1),
        }

    overall = {
        "n_total": tot_n,
        "router_top1": round(tot_route / tot_n, 4),
        "monolithic_acc": round(tot_mono / tot_n, 4),
        "routed_acc": round(tot_routed / tot_n, 4),
        "oracle_acc": round(tot_oracle / tot_n, 4),
        "routing_regret": round((tot_oracle - tot_routed) / tot_n, 4),
        "acc_gain_routed_vs_monolithic": round((tot_routed - tot_mono) / tot_n, 4),
        "monolithic_mean_ms": round(float(np.mean(all_mono_ms)), 2),
        "routed_mean_ms": round(float(np.mean(all_routed_ms)), 2),
        "speedup_vs_monolithic": round(float(np.mean(all_mono_ms)) / max(float(np.mean(all_routed_ms)), 0.01), 2),
        "monolithic_params_m": 596.0,
        "routed_mean_params_m": round(float(np.mean(all_r_params)), 1),
        "param_reduction_factor": round(596.0 / max(float(np.mean(all_r_params)), 1.0), 2),
    }
    out = {
        "overall": overall,
        "per_pipeline": summary_pipes,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = os.path.join(OUT_DIR, "exp4_end_to_end_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print("\nFINAL EXP 4 RESULTS:")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
