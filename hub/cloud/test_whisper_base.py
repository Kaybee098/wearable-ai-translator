import os
import csv
import time
import whisper
from sacrebleu.metrics import BLEU
from collections import defaultdict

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
OUTPUT_CSV = "docs/test-results/whisper_base_local_results.csv"

# local model once
print("=" * 60)
print(" Whisper 'base' local model test")
print(" Downloads ~140MB on first run - please wait")
print("=" * 60)

t_load = time.perf_counter()
model = whisper.load_model("base")
print(f" Model loaded in {time.perf_counter() - t_load:.1f}s\n")

bleu = BLEU(effective_order=True)
results = []

print(f"{'FILE':<32} {'LANG':<5} {'TIME':>6} {'BLEU':>6} {'STATUS':<11} TRANSCRIPTION")
print("-" * 105)

for filename, (lang, source_ref, _) in REFERENCES.items():

    folder = LANG_FOLDER[lang]
    filepath = os.path.join(AUDIO_BASE, folder, filename)

    if not os.path.exists(filepath):
        print(f" MISSING: {filepath}")
        continue

    # transcribe
    t0 = time.perf_counter()
    result = model.transcribe(filepath, language=lang)
    elapsed = time.perf_counter() - t0
    transcription = result["text"].strip()

    # accuracy: BLEU score vs source text
    score = bleu.sentence_score(transcription, [source_ref.lower()])
    bleu_score = round(score.score, 1)

    status = (
        "excellent"  if bleu_score >= 80 else
        "good"       if bleu_score >= 60 else
        "acceptable" if bleu_score >= 40 else
        "review"
    )
 
    print(f"  {filename:<30} {lang:<5} {elapsed:>5.2f}s  "
          f"{bleu_score:>5.1f}  {status:<11}  {transcription}")
 
    results.append({
        "filename":      filename,
        "language":      lang,
        "source_text":   source_ref,
        "transcription": transcription,
        "bleu_score":    bleu_score,
        "time_seconds":  round(elapsed, 3),
        "model":         "whisper-base-local",
        "status":        status,
    })
 
# ── summary ────────────────────────────────────────────────────────────────
if not results:
    print("\n  No clips processed. Check your audio files exist in docs/test-audio/")
    print("  Expected layout:")
    print("    docs/test-audio/afrikaans/af_01_goeie_more.wav")
    print("    docs/test-audio/zulu/zu_01_sawubona.wav")
    print("    docs/test-audio/sesotho/st_01_lumela.wav")
    print("    docs/test-audio/xhosa/xh_01_molo.wav")
else:
    avg_time = sum(r["time_seconds"] for r in results) / len(results)
    avg_bleu = sum(r["bleu_score"]   for r in results) / len(results)
 
    lang_scores = defaultdict(list)
    for r in results:
        lang_scores[r["language"]].append(r["bleu_score"])
 
    lang_targets = {"af": 85}
 
    print("\n" + "─" * 105)
    print(f"\n  Clips processed : {len(results)} / {len(REFERENCES)}")
    print(f"  Average time    : {avg_time:.2f}s per clip")
    print(f"  Average BLEU    : {avg_bleu:.1f}\n")
 
    print("  Per-language corpus BLEU:")
    print(f"  {'Lang':<8} {'Clips':>5}  {'Avg BLEU':>9}  {'Target':>7}  Result")
    print("  " + "─" * 42)
    for lang, scores in sorted(lang_scores.items()):
        avg    = round(sum(scores) / len(scores), 1)
        target = lang_targets.get(lang, 70)
        result = "PASS" if avg >= target else "below target"
        print(f"  {lang:<8} {len(scores):>5}  {avg:>9.1f}  {target:>6}%  {result}")
 
    # ── comparison hint ───────────────────────────────────────────────────
    print("\n  Compare with tiny model:")
    print("  → tiny results are in docs/test-results/whisper_tiny_local_results.csv")
    print("  → base results saved to", OUTPUT_CSV)
    print("\n  If base BLEU is higher than tiny by > 5 points, use base on the Pi.")
    print("  If they are similar, use tiny — it is faster and lighter on the Pi Zero 2 W.")
 
    # ── save CSV ──────────────────────────────────────────────────────────
    os.makedirs("docs/test-results", exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
 
    print(f"\n  Saved → {OUTPUT_CSV}")
 
    # ── side-by-side comparison if tiny results exist ─────────────────────
    tiny_csv = "docs/test-results/whisper_tiny_local_results.csv"
    if os.path.exists(tiny_csv):
        print("\n" + "─" * 105)
        print("  SIDE-BY-SIDE: tiny vs base BLEU per clip\n")
        tiny_map = {}
        with open(tiny_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tiny_map[row["filename"]] = float(row["bleu_score"])
 
        print(f"  {'FILE':<32} {'TINY':>6}  {'BASE':>6}  {'DIFF':>6}  WINNER")
        print("  " + "─" * 65)
        for r in results:
            tiny_score = tiny_map.get(r["filename"], None)
            if tiny_score is not None:
                diff   = round(r["bleu_score"] - tiny_score, 1)
                winner = "base" if diff > 1 else ("tiny" if diff < -1 else "tie")
                sign   = "+" if diff > 0 else ""
                print(f"  {r['filename']:<32} {tiny_score:>6.1f}  "
                      f"{r['bleu_score']:>6.1f}  {sign}{diff:>5.1f}  {winner}")