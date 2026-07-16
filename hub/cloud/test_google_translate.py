import os
import csv
import time
import requests
from dotenv import load_dotenv
from sacrebleu.metrics import BLEU
from collections import defaultdict

load_dotenv("hub/cloud/.env")

API_KEY    = os.getenv("GOOGLE_TRANSLATE_API_KEY")
TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"
OUTPUT_CSV = "docs/test-results/google_translate_results.csv"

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

def translate_text(text, source="af", target="en"):
    r = requests.post(
        TRANSLATE_URL,
        params={"key": API_KEY},
        json={"q": text, "source": source, "target": target}
    )
    data = r.json()
    if "data" not in data:
        raise Exception(f"API error: {data}")
    return data["data"]["translations"][0]["translatedText"]

bleu    = BLEU(effective_order=True)
results = []

print("=" * 75)
print("  Google Translate API — Afrikaans → English Test")
print("=" * 75)
print()
print(f"  {'SENTENCE':<38} {'TIME':>5}  {'BLEU':>6}  {'STATUS':<11}  TRANSLATION")
print("  " + "─" * 88)

for filename, (lang, source_text, reference_english) in REFERENCES.items():

    try:
        t0          = time.perf_counter()
        translation = translate_text(source_text, source=lang)
        elapsed     = time.perf_counter() - t0
    except Exception as e:
        print(f"  ERROR on {filename}: {e}")
        continue

    score      = bleu.sentence_score(translation.lower(), [reference_english.lower()])
    bleu_score = round(score.score, 1)
    status     = (
        "excellent"  if bleu_score >= 80 else
        "good"       if bleu_score >= 60 else
        "acceptable" if bleu_score >= 40 else
        "review"
    )

    short = source_text[:36] + ".." if len(source_text) > 36 else source_text
    print(f"  {short:<38} {elapsed:>4.2f}s  {bleu_score:>5.1f}  {status:<11}  {translation}")

    results.append({
        "filename":          filename,
        "language":          lang,
        "source_text":       source_text,
        "translation":       translation,
        "reference_english": reference_english,
        "bleu_score":        bleu_score,
        "time_seconds":      round(elapsed, 3),
        "model":             "google-translate-rest-api",
        "status":            status,
    })

if results:
    avg_time = sum(r["time_seconds"] for r in results) / len(results)
    avg_bleu = sum(r["bleu_score"]   for r in results) / len(results)

    print()
    print("  " + "─" * 88)
    print(f"\n  Sentences processed : {len(results)} / {len(REFERENCES)}")
    print(f"  Average time        : {avg_time:.2f}s per call")
    print(f"  Average BLEU        : {avg_bleu:.1f}")

    lang_scores = defaultdict(list)
    for r in results:
        lang_scores[r["language"]].append(r["bleu_score"])

    print(f"\n  {'Lang':<8} {'Sentences':>9}  {'Avg BLEU':>9}  {'Target':>7}  Result")
    print("  " + "─" * 48)
    for lang, scores in sorted(lang_scores.items()):
        avg    = round(sum(scores) / len(scores), 1)
        target = 88
        print(f"  {lang:<8} {len(scores):>9}  {avg:>9.1f}  {target:>6}%  {'PASS' if avg >= target else 'below target'}")

    os.makedirs("docs/test-results", exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n  Results saved → {OUTPUT_CSV}")