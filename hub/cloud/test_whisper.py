import os, csv, time
from openai import OpenAI
from sacrebleu.metrics import BLEU
from dotenv import load_dotenv
import whisper

api_key=os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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

AUDIO_BASE = "docs/test-audio"
OUTPUT_CSV = "docs/test-results/whisper_stt_results.csv"

bleu = BLEU(effective_order=True)

results = []

print(f"{'FILE':<30} {'LANG':<4} {'TIME':>6}  {'WER%':>6}  TRANSCRIPTION")
print("─" * 90)

for filename, (lang, source_ref, _) in REFERENCES.items():
    # find the file in the right subfolder
    lang_folder = {
        "af": "afrikaans"
        
    }[lang]
    filepath = os.path.join(AUDIO_BASE, lang_folder, filename)

    if not os.path.exists(filepath):
        print(f"  MISSING: {filepath}")
        continue

    # ── call Whisper API ──────────────────────────────────────────
    t_start = time.perf_counter()
    with open(filepath, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language=lang,          # pass ISO code for accuracy
            response_format="text"
        )
    elapsed = time.perf_counter() - t_start

    transcription = response.strip()

    # ── accuracy: character error rate vs source text ─────────────
    score = bleu.sentence_score(
        transcription.lower(),
        [source_ref.lower()]
    )
    bleu_score = round(score.score, 1)

    print(f"  {filename:<28} {lang:<4} {elapsed:>5.2f}s  {bleu_score:>5.1f}  {transcription}")

    results.append({
        "filename":       filename,
        "language":       lang,
        "source_text":    source_ref,
        "transcription":  transcription,
        "bleu_score":     bleu_score,
        "time_seconds":   round(elapsed, 3),
        "status":         "pass" if bleu_score >= 40 else "review"
    })

# ── save to CSV ───────────────────────────────────────────────────
os.makedirs("docs/test-results", exist_ok=True)
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)




# ── summary ───────────────────────────────────────────────────────
print("\n" + "─" * 90)
avg_time  = sum(r["time_seconds"] for r in results) / len(results)
avg_bleu  = sum(r["bleu_score"]   for r in results) / len(results)
print(f"  Average time : {avg_time:.2f}s per clip")
print(f"  Average BLEU : {avg_bleu:.1f}")
print(f"  Results saved: {OUTPUT_CSV}")