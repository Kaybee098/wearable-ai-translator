"""
latency_profiler.py
===================
Complex Task 2 — Role 1A (Mbuso Moteke 240728599)
Wearable AI Audio Translator

What this does:
- Runs the full cloud pipeline on a set of test audio clips
- Records exactly how long each stage takes (STT, Translation, TTS)
- Saves per-sentence timing data to CSV
- Generates a stacked bar chart showing latency breakdown
- Reports pass/fail against the 2.5s target

Usage:
    python hub/cloud/latency_profiler.py                    # runs on all clips in docs/test-audio/spanish/
    python hub/cloud/latency_profiler.py --lang af          # runs on Afrikaans clips
    python hub/cloud/latency_profiler.py --demo             # runs on 5 built-in demo sentences
    python hub/cloud/latency_profiler.py --clip path/to.wav # runs on a single file
    python hub/cloud/latency_profiler.py --sentences 5      # runs on first N clips only
"""

import os
import sys
import csv
import time
import glob
import argparse
import requests
from io import BytesIO
from dotenv import load_dotenv

load_dotenv("hub/cloud/.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY") or os.getenv("GOOGLE_API_KEY")
TRANSLATE_URL  = "https://translation.googleapis.com/language/translate/v2"

OUTPUT_CSV   = "docs/test-results/latency_results.csv"
OUTPUT_CHART = "docs/dashboard/latency_chart.png"
TARGET_S     = 2.5   # cloud pipeline latency target in seconds

os.makedirs("docs/test-results", exist_ok=True)
os.makedirs("docs/dashboard",    exist_ok=True)

# ── Demo sentences (used when --demo flag is set) ──────────────────────────
DEMO_SENTENCES = {
    "es": [
        "Hola, necesito ayuda en el hospital, por favor.",
        "¿Dónde está la escuela más cercana?",
        "Buenos días, ¿cómo te llamas?",
        "Tengo mucho dolor en el estómago.",
        "¿Puede llamar a un médico, por favor?",
    ],
    "af": [
        "Goeie môre, hoe gaan dit met jou?",
        "Ek het hulp nodig by die hospitaal.",
        "Waar is die naaste skool?",
        "Baie dankie vir jou hulp.",
        "Ek verstaan nie Engels nie.",
    ],
    "zu": [
        "Sawubona, ngicela usizo.",
        "Ngiyabonga kakhulu.",
        "Ngiyagula, ngidinga udokotela.",
        "Sikhona isibhedlela eduze?",
        "Ngingakusiza kanjani?",
    ],
}


# ══════════════════════════════════════════════════════════════════════════
# STAGE TIMERS
# ══════════════════════════════════════════════════════════════════════════
def timed_stt(audio_path, lang):
    """Run STT and return (text, elapsed_seconds, method)."""
    t0 = time.perf_counter()
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model="whisper-1", file=f, language=lang, response_format="text"
            )
        return resp.strip(), round(time.perf_counter()-t0, 3), "whisper-api"
    except Exception as e:
        print(f"    [STT] API failed ({e}) — using local Whisper tiny")
        try:
            import whisper
            model = whisper.load_model("tiny")
            result = model.transcribe(audio_path, language=lang)
            return result["text"].strip(), round(time.perf_counter()-t0, 3), "whisper-tiny"
        except Exception as e2:
            return "", round(time.perf_counter()-t0, 3), f"error: {e2}"


def timed_translate(text, source_lang):
    """Run Google Translate and return (translation, elapsed_seconds)."""
    t0 = time.perf_counter()
    try:
        r = requests.post(
            TRANSLATE_URL,
            params={"key": GOOGLE_API_KEY},
            json={"q": text, "source": source_lang, "target": "en"},
            verify=False
        )
        data = r.json()
        translation = data["data"]["translations"][0]["translatedText"]
        return translation, round(time.perf_counter()-t0, 3)
    except Exception as e:
        return f"[translation error: {e}]", round(time.perf_counter()-t0, 3)


def timed_tts(text):
    """Run gTTS and return (elapsed_seconds, method)."""
    t0 = time.perf_counter()
    try:
        from gtts import gTTS
        buf = BytesIO()
        gTTS(text=text, lang="en", slow=False).write_to_fp(buf)
        return round(time.perf_counter()-t0, 3), "gtts"
    except Exception as e:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.say(text)
            engine.runAndWait()
            return round(time.perf_counter()-t0, 3), "pyttsx3"
        except Exception as e2:
            return round(time.perf_counter()-t0, 3), f"error: {e2}"


# ══════════════════════════════════════════════════════════════════════════
# CORE PROFILER
# ══════════════════════════════════════════════════════════════════════════
def profile_sentence(audio_path=None, demo_text=None, lang="es", index=1):
    """
    Profile one sentence through the full pipeline.
    Returns a dict with all timing data.
    """
    row = {
        "index":        index,
        "lang":         lang,
        "audio_file":   os.path.basename(audio_path) if audio_path else "demo",
        "source_text":  "",
        "english_text": "",
        "stt_time":     0.0,
        "trans_time":   0.0,
        "tts_time":     0.0,
        "total_time":   0.0,
        "stt_method":   "",
        "tts_method":   "",
        "status":       "",
    }

    t_total = time.perf_counter()

    # Stage 1 — STT
    if demo_text:
        row["source_text"] = demo_text
        row["stt_time"]    = 0.0
        row["stt_method"]  = "demo-skip"
    else:
        text, stt_t, method = timed_stt(audio_path, lang)
        row["source_text"] = text
        row["stt_time"]    = stt_t
        row["stt_method"]  = method

    # Stage 2 — Translation
    en_text, trans_t = timed_translate(row["source_text"], lang)
    row["english_text"] = en_text
    row["trans_time"]   = trans_t

    # Stage 3 — TTS
    tts_t, tts_method = timed_tts(en_text)
    row["tts_time"]   = tts_t
    row["tts_method"] = tts_method

    row["total_time"] = round(time.perf_counter() - t_total, 3)
    row["status"]     = "PASS" if row["total_time"] <= TARGET_S else "FAIL"

    return row


def print_row(row):
    status_sym = "✓" if row["status"] == "PASS" else "✗"
    print(f"  [{row['index']:>2}] {status_sym}  "
          f"STT={row['stt_time']:.2f}s  "
          f"Trans={row['trans_time']:.2f}s  "
          f"TTS={row['tts_time']:.2f}s  "
          f"│  TOTAL={row['total_time']:.2f}s  "
          f"│  {row['english_text'][:50]}")


# ══════════════════════════════════════════════════════════════════════════
# CHART GENERATOR
# ══════════════════════════════════════════════════════════════════════════
def generate_chart(results):
    """
    Generate a stacked bar chart of latency breakdown per sentence.
    Saves to docs/dashboard/latency_chart.png
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("\n  [CHART] matplotlib not installed — skipping chart generation")
        print("  Install with: python -m pip install matplotlib")
        return

    n       = len(results)
    labels  = [f"S{r['index']}" for r in results]
    stt     = [r["stt_time"]   for r in results]
    trans   = [r["trans_time"] for r in results]
    tts     = [r["tts_time"]   for r in results]
    totals  = [r["total_time"] for r in results]

    x = np.arange(n)
    bar_w = min(0.55, 6.0/n)

    fig, axes = plt.subplots(2, 1, figsize=(max(10, n*1.1), 9),
                              gridspec_kw={"height_ratios":[3,1]})
    fig.patch.set_facecolor("#F8F9FA")

    # ── Top chart: stacked bars ─────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#F8F9FA")

    b1 = ax.bar(x, stt,   width=bar_w, label="STT (Whisper API)",  color="#2471A3", zorder=3)
    b2 = ax.bar(x, trans, width=bar_w, label="Translation (Google)",color="#0F6E56",
                bottom=stt, zorder=3)
    b3 = ax.bar(x, tts,   width=bar_w, label="TTS (gTTS)",          color="#1D9E75",
                bottom=[s+t for s,t in zip(stt,trans)], zorder=3)

    # Target line
    ax.axhline(y=TARGET_S, color="#C0392B", linewidth=2, linestyle="--",
               label=f"Target ({TARGET_S}s)", zorder=4)

    # Value labels on top of bars
    for i, (total, status) in enumerate(zip(totals, [r["status"] for r in results])):
        color = "#0F6E56" if status == "PASS" else "#C0392B"
        ax.text(x[i], total+0.03, f"{total:.2f}s", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Time (seconds)", fontsize=11)
    ax.set_title(f"Cloud Pipeline Latency Breakdown  ·  {len(results)} Sentences  ·  Target < {TARGET_S}s",
                 fontsize=13, fontweight="bold", color="#1A3A6B", pad=12)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax.set_ylim(0, max(totals) * 1.25)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Bottom chart: pass/fail ─────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#F8F9FA")
    colors_pf = ["#0F6E56" if r["status"]=="PASS" else "#C0392B" for r in results]
    ax2.bar(x, [1]*n, width=bar_w, color=colors_pf, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_yticks([])
    ax2.set_title("Pass / Fail  (green = PASS, red = FAIL)", fontsize=10, color="#555555")
    for i, r in enumerate(results):
        ax2.text(x[i], 0.5, "✓" if r["status"]=="PASS" else "✗",
                 ha="center", va="center", fontsize=14,
                 color=WHITE, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    # ── Stats annotation ────────────────────────────────────────────────
    passed   = sum(1 for r in results if r["status"]=="PASS")
    avg_tot  = sum(totals)/n
    avg_stt  = sum(stt)/n
    avg_tr   = sum(trans)/n
    avg_tts  = sum(tts)/n

    stats_txt = (
        f"Sentences: {n}  ·  Passed: {passed}/{n}  ·  "
        f"Avg total: {avg_tot:.2f}s  ·  "
        f"Avg STT: {avg_stt:.2f}s ({avg_stt/avg_tot*100:.0f}%)  ·  "
        f"Avg Trans: {avg_tr:.2f}s ({avg_tr/avg_tot*100:.0f}%)  ·  "
        f"Avg TTS: {avg_tts:.2f}s ({avg_tts/avg_tot*100:.0f}%)"
    )
    fig.text(0.5, 0.01, stats_txt, ha="center", fontsize=9,
             color="#555555", style="italic")
    fig.text(0.5, -0.01,
             "Wearable AI Audio Translator  ·  Role 1A  ·  Mbuso Moteke 240728599  ·  CPUT 2026",
             ha="center", fontsize=8, color="#8899AA")

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(OUTPUT_CHART, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [CHART] Saved → {OUTPUT_CHART}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def run_profiler(clips=None, demo_text_list=None, lang="es", limit=None):
    """Run the full latency profiler on a list of clips or demo texts."""

    print("=" * 72)
    print("  WEARABLE AI AUDIO TRANSLATOR — LATENCY PROFILER")
    print("=" * 72)
    print(f"  Language: {lang.upper()}  ·  Target: <{TARGET_S}s")
    print()
    print(f"  {'#':>3}   {'STT':>7}  {'Trans':>7}  {'TTS':>6}  │  {'TOTAL':>7}  TRANSLATION")
    print("  " + "─"*72)

    results = []

    # Demo mode
    if demo_text_list:
        texts = demo_text_list[:limit] if limit else demo_text_list
        for i, text in enumerate(texts, 1):
            print(f"\n  Running sentence {i}/{len(texts)}...")
            row = profile_sentence(demo_text=text, lang=lang, index=i)
            print_row(row)
            results.append(row)

    # Audio file mode
    elif clips:
        clip_list = clips[:limit] if limit else clips
        for i, clip in enumerate(clip_list, 1):
            print(f"\n  [{i}/{len(clip_list)}] {os.path.basename(clip)}")
            row = profile_sentence(audio_path=clip, lang=lang, index=i)
            print_row(row)
            results.append(row)

    if not results:
        print("  No sentences processed.")
        return

    # ── Summary ──────────────────────────────────────────────────────────
    passed   = sum(1 for r in results if r["status"] == "PASS")
    avg_tot  = sum(r["total_time"]  for r in results) / len(results)
    avg_stt  = sum(r["stt_time"]    for r in results) / len(results)
    avg_tr   = sum(r["trans_time"]  for r in results) / len(results)
    avg_tts  = sum(r["tts_time"]    for r in results) / len(results)

    print()
    print("=" * 72)
    print("  RESULTS SUMMARY")
    print("=" * 72)
    print(f"  Sentences tested    : {len(results)}")
    print(f"  PASS (≤{TARGET_S}s)      : {passed} / {len(results)}")
    print(f"  FAIL (>{TARGET_S}s)      : {len(results)-passed} / {len(results)}")
    print()
    print(f"  Average STT time    : {avg_stt:.3f}s  ({avg_stt/avg_tot*100:.0f}% of total)")
    print(f"  Average Trans time  : {avg_tr:.3f}s  ({avg_tr/avg_tot*100:.0f}% of total)")
    print(f"  Average TTS time    : {avg_tts:.3f}s  ({avg_tts/avg_tot*100:.0f}% of total)")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Average TOTAL time  : {avg_tot:.3f}s  "
          f"  → {'PASS ✓' if avg_tot <= TARGET_S else 'FAIL ✗'}")
    print(f"  Best sentence       : {min(r['total_time'] for r in results):.3f}s")
    print(f"  Worst sentence      : {max(r['total_time'] for r in results):.3f}s")
    print("=" * 72)

    # ── Save CSV ──────────────────────────────────────────────────────────
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Results saved → {OUTPUT_CSV}")

    # ── Generate chart ────────────────────────────────────────────────────
    generate_chart(results)

    return results


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wearable AI Audio Translator — Latency Profiler"
    )
    parser.add_argument("--lang", default="es",
        help="Source language ISO code (default: es)")
    parser.add_argument("--demo", action="store_true",
        help="Run on built-in demo sentences (no audio files needed)")
    parser.add_argument("--clip", default=None,
        help="Path to a single audio clip to profile")
    parser.add_argument("--sentences", type=int, default=None,
        help="Limit to first N sentences")
    args = parser.parse_args()

    if args.demo:
        texts = DEMO_SENTENCES.get(args.lang, DEMO_SENTENCES["es"])
        run_profiler(demo_text_list=texts, lang=args.lang, limit=args.sentences)

    elif args.clip:
        run_profiler(clips=[args.clip], lang=args.lang)

    else:
        # Auto-find clips in docs/test-audio/<lang>/
        lang_folders = {
            "es":  "docs/captured-audio/spanish",
            "af":  "docs/captured-audio/afrikaans",
            "zu":  "docs/captured-audio/zulu",
            "xh":  "docs/captured-audio/xhosa",
            "st":  "docs/captured-audio/sesotho",
            "nso": "docs/captured-audio/sepedi",
        }
        folder = lang_folders.get(args.lang, f"docs/captured-audio/{args.lang}")
        clips  = sorted(glob.glob(os.path.join(folder, "*.wav")))

        if not clips:
            print(f"No WAV files found in {folder}")
            print("Run with --demo to use built-in sentences instead:")
            print(f"  python hub/cloud/latency_profiler.py --demo --lang {args.lang}")
            sys.exit(1)

        run_profiler(clips=clips, lang=args.lang, limit=args.sentences)