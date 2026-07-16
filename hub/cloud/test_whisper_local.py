import os
import csv
import time
import whisper
from sacrebleu.metrics import BLEU

# ── reference translations ────────────────────────────────────────
REFERENCES = {
 "afr_01_However.wav":         ("af",  "Goede is echter ook deel van jaf, maar nie zenie.",                                    "However, good is also part of jaf, but not zenie."),
 "afr_02_Write_down.wav":      ("af",  "Skryf jylle idees van ei die bespreking neer.",                                        "Write down your ideas from the discussion."),
 "afr_03_The geoloop.wav":     ("af",  "Die geoloop bepaal mooi hoe die lava vloei en die gesteentes groei.",                  "The geoloop determines how the lava flows and the rocks grow."),
 "afr_04_Maths_parallel.wav":  ("af",  "Een snydende lijn sny twee of meer evenweidig lyne mekaar sny.",                       "One intersecting line intersects two or more parallel lines intersecting each other."),
 "afr_05_Premier_legue.wav":   ("af",  "In die Engelse Premierliga het Leicester City vir Chelsea met 8-10 over 6 geklop.",    "In the English Premier League, Leicester City beat Chelsea 8-10 over 6."),
 "afr_06_Australia.wav":       ("af",  "Daar sal een toetswedstrijd tussen Sri Lanka en Australië gespeel word.",              "There will be one test match played between Sri Lanka and Australia."),
 "afr_07_Azalka.wav":          ("af",  "Azalka sy eiesoortige idee sluit aan by zijn boeddhisme en die Nieuwe Era beweging.",  "Azalka's unique idea connects with his Buddhism and the New Age movement."),
 "afr_08_Today.wav":           ("af",  "Vandaag het ons ook heel moderne wonings.",                                            "Today we also have very modern homes.")
}
LANG_FOLDER = {
    "af": "afrikaans"   
}

AUDIO_BASE = "docs/test-audio"
OUTPUT_CSV = "docs/test-results/whisper_tiny_local_results.csv"

# local model once 
print("Loading Whisper 'tiny' model locally...")
model_load_start = time.perf_counter()
model = whisper.load_model("tiny")
print(f"Model loaded in {time.perf_counter() - model_load_start:.1f}s\n")

bleu = BLEU(effective_order=True)
results = []

print(f"{'FILE':<32} {'LANG':<5} {'TIME':>6} {'BLEU':>6} {'STATUS':<10} TRANSCRIPTION")
print("-" * 100)

for filename, (lang, source_ref, _) in REFERENCES.items():

    folder = LANG_FOLDER[lang]
    filepath = os.path.join(AUDIO_BASE, folder, filename)

    if not os.path.exists(filepath):
        print(f" MISSING: {filepath}")
        print(f" Make sure he file exists in docs/test-audio/{folder}/")
        continue

    # Whisper tiny
    t_start = time.perf_counter()
    result = model.transcribe(filepath, language = lang)
    elapsed = time.perf_counter() - t_start

    transcription = result["text"].strip()

    # accuracy: BLEU score vs source text
    score = bleu.sentence_score(transcription.lower(), [source_ref.lower()])
    bleu_score = round(score.score, 1)

    status = (
        "excellent"     if bleu_score >= 80 else
        "good"          if bleu_score >= 60 else
        "acceptable"    if bleu_score >= 40 else
        "review"
    )

    print(f" {filename:<30} {lang:<5} {elapsed:>5.2f}s {bleu_score:>5.1f} {status:<10} {transcription}")

    results.append({
        "filename":         filename,
        "language":         lang,
        "source_text":      source_ref,
        "transcription":    transcription,
        "bleu_score":       bleu_score,
        "time_seconds":     round(elapsed, 3),
        "model":            "whisper-tiny-local",
        "status":           status
    })

# summary
if results:
    print("\n" + "-" * 100)
    avarage_time = sum(r["time_seconds"] for r in results) / len(results)
    avarage_bleu = sum(r["bleu_score"] for r in results) / len(results)

    print(f"\n Clips precessed: {len(results)} / {len(REFERENCES)}")
    print(f" Avarage time: {avarage_time:.2f}s per clip")
    print(f" Avarage BLEU score: {avarage_bleu:.2f}")

    # language breakdown
    from collections import defaultdict
    lang_scores = defaultdict(list)
    for r in results:
        lang_scores[r["language"]].append(r["bleu_score"])

    print("\n language avarage BLEU score: ")
    lang_target = {"af": 85}
    for lang, scores, in sorted(lang_scores.items()):
        avarage = sum(scores) / len(scores)
        target = lang_target.get(lang, 70)
        flag = "PASS" if avarage >= target else "FAIL, BELOW TARGET"
        print(f" {lang} -> {avarage:.1f} (target: {target}%) {flag}")

    # save to CSV
    os.makedirs("docs/test-results", exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames = results[0].keys())
        writer.writeheader()
        writer.writerows(results)

        print(f"\n results saved to {OUTPUT_CSV}")

else: 
    print("\n No clips were precessed. Check if that audio file exists in docs/test-audio/")
    print("  Expected Structure:")
    print("docs/test-audio/afrikaaans/afr_01_However.wav")