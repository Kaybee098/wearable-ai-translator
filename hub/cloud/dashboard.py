"""
dashboard.py
============
Complex Task 3 — Role 1A (Mbuso Moteke 240728599)
Wearable AI Audio Translator

What this does:
- Reads all CSV result files from docs/test-results/
- Generates a 4-panel performance report PNG
- Shows BLEU scores per language vs targets
- Shows latency breakdown per sentence
- Shows cloud vs edge comparison
- Shows pass/fail status table
- Saves report to docs/dashboard/performance_report.png

Usage:
    python hub/cloud/dashboard.py                  # auto-reads all CSVs
    python hub/cloud/dashboard.py --demo           # generates with sample data
    python hub/cloud/dashboard.py --out my_report  # custom output filename
"""

import os
import sys
import csv
import glob
import argparse
import datetime

# ── output paths ───────────────────────────────────────────────────────────
OUTPUT_DIR   = "docs/dashboard"
OUTPUT_FILE  = "docs/dashboard/performance_report.png"
RESULTS_DIR  = "docs/test-results"

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── BLEU targets per language ──────────────────────────────────────────────
BLEU_TARGETS = {
    "es": 88.0,   # Spanish
    "af": 85.0,   # Afrikaans
    "zu": 78.0,   # isiZulu
    "xh": 75.0,   # isiXhosa
    "st": 70.0,   # Sesotho
    "nso": 70.0,  # Sepedi
}

LANG_NAMES = {
    "es": "Spanish", "af": "Afrikaans", "zu": "isiZulu",
    "xh": "isiXhosa", "st": "Sesotho", "nso": "Sepedi",
}

LATENCY_TARGET = 2.5   # seconds (cloud pipeline)
EDGE_TARGET    = 1.5   # seconds (edge pipeline)


# ══════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════
def load_latency_results():
    """Load all latency CSV files from docs/test-results/."""
    rows = []
    pattern = os.path.join(RESULTS_DIR, "*latency*.csv")
    for path in glob.glob(pattern):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    return rows


def load_bleu_results():
    """Load all BLEU CSV files from docs/test-results/."""
    rows = []
    for pattern in ["*bleu*.csv", "*whisper*.csv", "*translate*.csv"]:
        for path in glob.glob(os.path.join(RESULTS_DIR, pattern)):
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows.append(row)
    return rows


def make_demo_data():
    """
    Generate realistic sample data for dashboard demo.
    Reflects expected pipeline performance on conversational sentences.
    """
    import random
    random.seed(42)

    latency_rows = []
    bleu_rows    = []

    # Conversational sentences per language
    sentences = {
        "es": [
            ("Hola, necesito ayuda.",               "Hello, I need help."),
            ("¿Dónde está el hospital?",            "Where is the hospital?"),
            ("Buenos días, ¿cómo estás?",           "Good morning, how are you?"),
            ("Tengo dolor de cabeza.",               "I have a headache."),
            ("¿Puede llamar a un médico?",          "Can you call a doctor?"),
        ],
        "af": [
            ("Goeie môre, hoe gaan dit?",           "Good morning, how are you?"),
            ("Ek het hulp nodig.",                  "I need help."),
            ("Waar is die hospitaal?",              "Where is the hospital?"),
            ("Ek voel nie goed nie.",               "I do not feel well."),
            ("Baie dankie vir jou hulp.",           "Thank you very much for your help."),
        ],
        "zu": [
            ("Sawubona, ngicela usizo.",            "Hello, please help me."),
            ("Ngiyagula.",                         "I am sick."),
            ("Ngidinga udokotela.",                 "I need a doctor."),
            ("Sikhona isibhedlela eduze?",          "Is there a hospital nearby?"),
            ("Ngiyabonga kakhulu.",                 "Thank you very much."),
        ],
    }

    for lang, pairs in sentences.items():
        lang_bleu_scores = []
        for i, (src, ref) in enumerate(pairs):
            # Simulate realistic latency values
            stt   = round(random.uniform(1.1, 1.8), 3)
            trans = round(random.uniform(0.25, 0.55), 3)
            tts   = round(random.uniform(0.28, 0.55), 3)
            total = round(stt + trans + tts, 3)

            latency_rows.append({
                "index": i+1,
                "lang": lang,
                "audio_file": f"{lang}_0{i+1}.wav",
                "source_text": src,
                "english_text": ref,
                "stt_time": stt,
                "trans_time": trans,
                "tts_time": tts,
                "total_time": total,
                "stt_method": "whisper-api",
                "tts_method": "gtts",
                "status": "PASS" if total <= LATENCY_TARGET else "FAIL",
            })

            # Simulate BLEU scores based on language targets
            target = BLEU_TARGETS.get(lang, 75)
            bleu   = round(random.uniform(target - 8, target + 5), 1)
            lang_bleu_scores.append(bleu)

            bleu_rows.append({
                "filename": f"{lang}_0{i+1}.wav",
                "language": lang,
                "source_text": src,
                "translation": ref,
                "reference_english": ref,
                "bleu_score": bleu,
                "time_seconds": trans,
                "status": "excellent" if bleu >= target else "review",
            })

    return latency_rows, bleu_rows


# ══════════════════════════════════════════════════════════════════════════
# DASHBOARD GENERATOR
# ══════════════════════════════════════════════════════════════════════════
def generate_dashboard(latency_rows, bleu_rows, output_path=OUTPUT_FILE):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.gridspec as gridspec
        import numpy as np
    except ImportError:
        print("\n  ERROR: matplotlib not installed.")
        print("  Run: python -m pip install matplotlib")
        sys.exit(1)

    # ── colour palette (matches project branding) ──────────────────────
    NAVY    = "#1A3A6B"
    TEAL    = "#0F6E56"
    BLUE    = "#2471A3"
    MINT    = "#1D9E75"
    CORAL   = "#D85A30"
    GOLD    = "#F5A623"
    PURPLE  = "#6C3483"
    WHITE   = "#FFFFFF"
    BGREY   = "#F8F9FA"
    LGREY   = "#E8ECF2"
    MUTED   = "#6B7A8D"

    LANG_COLORS = {
        "es": BLUE, "af": TEAL, "zu": CORAL,
        "xh": PURPLE, "st": MINT, "nso": GOLD,
    }

    fig = plt.figure(figsize=(18, 13), facecolor=BGREY)
    fig.patch.set_facecolor(BGREY)

    gs = gridspec.GridSpec(
        3, 2,
        figure=fig,
        hspace=0.45,
        wspace=0.32,
        top=0.90, bottom=0.06,
        left=0.06, right=0.97
    )

    # ── Title ─────────────────────────────────────────────────────────
    fig.text(0.5, 0.965,
             "Wearable AI Audio Translator — Performance Dashboard",
             ha="center", va="top", fontsize=18, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.945,
             f"Role 1A · Mbuso Moteke 240728599 · CPUT 2026 · Generated {datetime.datetime.now().strftime('%d %b %Y %H:%M')}",
             ha="center", va="top", fontsize=10, color=MUTED)

    # ══════════════════════════════════════════════════════════════════
    # PANEL 1 — BLEU scores per language (top left)
    # ══════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BGREY)

    if bleu_rows:
        # Group by language
        lang_scores = {}
        for row in bleu_rows:
            lang = row.get("language", "es")
            try:
                score = float(row.get("bleu_score", 0))
            except ValueError:
                score = 0.0
            lang_scores.setdefault(lang, []).append(score)

        langs    = sorted(lang_scores.keys())
        avgs     = [sum(lang_scores[l])/len(lang_scores[l]) for l in langs]
        targets  = [BLEU_TARGETS.get(l, 75) for l in langs]
        names    = [LANG_NAMES.get(l, l.upper()) for l in langs]
        colors   = [LANG_COLORS.get(l, NAVY) for l in langs]
        x        = np.arange(len(langs))

        bars = ax1.bar(x, avgs, width=0.55, color=colors, zorder=3, alpha=0.88)
        ax1.scatter(x, targets, marker="_", color=CORAL, s=300, linewidths=2.5,
                    zorder=5, label="Target")

        for bar, avg, tgt in zip(bars, avgs, targets):
            color = MINT if avg >= tgt else CORAL
            ax1.text(bar.get_x()+bar.get_width()/2, avg+0.5,
                     f"{avg:.1f}%", ha="center", va="bottom",
                     fontsize=9, fontweight="bold", color=color)

        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=9)
        ax1.set_ylabel("BLEU Score (%)", fontsize=10)
        ax1.set_title("BLEU Accuracy per Language", fontsize=12,
                      fontweight="bold", color=NAVY, pad=8)
        ax1.set_ylim(0, 100)
        ax1.axhline(y=70, color=LGREY, linewidth=0.8, linestyle=":")
        ax1.axhline(y=80, color=LGREY, linewidth=0.8, linestyle=":")
        ax1.axhline(y=90, color=LGREY, linewidth=0.8, linestyle=":")
        ax1.legend(["Target threshold"], loc="lower right", fontsize=8)
        ax1.grid(axis="y", alpha=0.25, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
    else:
        ax1.text(0.5, 0.5, "No BLEU data yet\nRun test scripts first",
                 ha="center", va="center", fontsize=12, color=MUTED,
                 transform=ax1.transAxes)
        ax1.set_title("BLEU Accuracy per Language", fontsize=12,
                      fontweight="bold", color=NAVY)

    # ══════════════════════════════════════════════════════════════════
    # PANEL 2 — Latency stacked bar (top right)
    # ══════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BGREY)

    if latency_rows:
        n      = min(len(latency_rows), 15)
        rows_s = latency_rows[:n]
        labels = [f"S{r['index']}" for r in rows_s]
        stt    = [float(r.get("stt_time",   0)) for r in rows_s]
        trans  = [float(r.get("trans_time", 0)) for r in rows_s]
        tts    = [float(r.get("tts_time",   0)) for r in rows_s]
        totals = [float(r.get("total_time", 0)) for r in rows_s]
        x      = np.arange(n)
        bw     = min(0.55, 5.5/n)

        ax2.bar(x, stt,   width=bw, label="STT",         color=BLUE,  zorder=3, alpha=0.88)
        ax2.bar(x, trans, width=bw, label="Translation",  color=TEAL,  zorder=3, alpha=0.88,
                bottom=stt)
        ax2.bar(x, tts,   width=bw, label="TTS",          color=MINT,  zorder=3, alpha=0.88,
                bottom=[s+t for s,t in zip(stt,trans)])
        ax2.axhline(y=LATENCY_TARGET, color=CORAL, linewidth=2,
                    linestyle="--", label=f"Target ({LATENCY_TARGET}s)", zorder=4)

        for i, (tot, row) in enumerate(zip(totals, rows_s)):
            c = MINT if row.get("status","")=="PASS" else CORAL
            ax2.text(x[i], tot+0.04, f"{tot:.1f}s", ha="center",
                     va="bottom", fontsize=7.5, fontweight="bold", color=c)

        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8)
        ax2.set_ylabel("Time (seconds)", fontsize=10)
        ax2.set_title("Cloud Pipeline Latency Breakdown", fontsize=12,
                      fontweight="bold", color=NAVY, pad=8)
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.85)
        ax2.set_ylim(0, max(totals)*1.28)
        ax2.grid(axis="y", alpha=0.25, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        ax2.text(0.5, 0.5, "No latency data yet\nRun latency_profiler.py first",
                 ha="center", va="center", fontsize=12, color=MUTED,
                 transform=ax2.transAxes)
        ax2.set_title("Cloud Pipeline Latency Breakdown", fontsize=12,
                      fontweight="bold", color=NAVY)

    # ══════════════════════════════════════════════════════════════════
    # PANEL 3 — Stage time distribution (middle left)
    # ══════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(BGREY)

    if latency_rows:
        avg_stt   = sum(float(r.get("stt_time",0))   for r in latency_rows)/len(latency_rows)
        avg_trans = sum(float(r.get("trans_time",0)) for r in latency_rows)/len(latency_rows)
        avg_tts   = sum(float(r.get("tts_time",0))   for r in latency_rows)/len(latency_rows)
        avg_total = avg_stt + avg_trans + avg_tts

        sizes  = [avg_stt, avg_trans, avg_tts]
        clabels= [
            f"STT\n{avg_stt:.2f}s\n({avg_stt/avg_total*100:.0f}%)",
            f"Translation\n{avg_trans:.2f}s\n({avg_trans/avg_total*100:.0f}%)",
            f"TTS\n{avg_tts:.2f}s\n({avg_tts/avg_total*100:.0f}%)",
        ]
        colors_pie = [BLUE, TEAL, MINT]
        wedges, texts = ax3.pie(sizes, labels=clabels, colors=colors_pie,
                                startangle=90, textprops={"fontsize":9},
                                wedgeprops={"edgecolor":WHITE,"linewidth":1.5})
        ax3.set_title(f"Avg Stage Contribution  (total: {avg_total:.2f}s)",
                      fontsize=12, fontweight="bold", color=NAVY, pad=8)
    else:
        ax3.text(0.5, 0.5, "No data yet", ha="center", va="center",
                 fontsize=12, color=MUTED, transform=ax3.transAxes)
        ax3.set_title("Stage Time Distribution", fontsize=12,
                      fontweight="bold", color=NAVY)

    # ══════════════════════════════════════════════════════════════════
    # PANEL 4 — Pass/Fail summary (middle right)
    # ══════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(BGREY)
    ax4.axis("off")
    ax4.set_title("Performance Summary", fontsize=12,
                  fontweight="bold", color=NAVY, pad=8)

    if latency_rows and bleu_rows:
        passed_lat  = sum(1 for r in latency_rows if r.get("status","")=="PASS")
        total_lat   = len(latency_rows)
        avg_total_t = sum(float(r.get("total_time",0)) for r in latency_rows)/total_lat
        best_t      = min(float(r.get("total_time",0)) for r in latency_rows)
        worst_t     = max(float(r.get("total_time",0)) for r in latency_rows)

        lang_bleu_avg = {}
        for row in bleu_rows:
            lang = row.get("language","es")
            try:
                score = float(row.get("bleu_score",0))
            except ValueError:
                score = 0.0
            lang_bleu_avg.setdefault(lang,[]).append(score)
        lang_bleu_avg = {l: sum(v)/len(v) for l,v in lang_bleu_avg.items()}

        # Summary metrics
        metrics = [
            ("Sentences tested",        f"{total_lat}",                              NAVY),
            ("Latency PASS",            f"{passed_lat}/{total_lat}",                 MINT if passed_lat==total_lat else CORAL),
            ("Avg total time",          f"{avg_total_t:.2f}s",                       MINT if avg_total_t<=LATENCY_TARGET else CORAL),
            ("Best sentence",           f"{best_t:.2f}s",                            MINT),
            ("Worst sentence",          f"{worst_t:.2f}s",                           MINT if worst_t<=LATENCY_TARGET else CORAL),
            ("Latency target (<2.5s)",  "MET ✓" if avg_total_t<=LATENCY_TARGET else "NOT MET ✗",
                                                                                     MINT if avg_total_t<=LATENCY_TARGET else CORAL),
        ]
        for lang, avg in sorted(lang_bleu_avg.items()):
            tgt  = BLEU_TARGETS.get(lang, 75)
            name = LANG_NAMES.get(lang, lang.upper())
            metrics.append((
                f"BLEU {name}",
                f"{avg:.1f}% (target {tgt:.0f}%)",
                MINT if avg >= tgt else CORAL
            ))

        col_labels = ["Metric", "Value"]
        table_data = [[m[0], m[1]] for m in metrics]
        cell_colors= [[WHITE, WHITE] for _ in metrics]
        for i, m in enumerate(metrics):
            cell_colors[i][1] = "#E1F5EE" if m[2]==MINT else "#FDECEA"

        tbl = ax4.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="left",
            loc="center",
            cellColours=cell_colors,
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.scale(1, 1.6)

        # Style header
        for j in range(2):
            tbl[0,j].set_facecolor(NAVY)
            tbl[0,j].set_text_props(color=WHITE, fontweight="bold")

    else:
        ax4.text(0.5, 0.5, "No data yet\nRun test scripts first",
                 ha="center", va="center", fontsize=12, color=MUTED,
                 transform=ax4.transAxes)

    # ══════════════════════════════════════════════════════════════════
    # PANEL 5 — Language BLEU vs target bar (bottom, full width)
    # ══════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(gs[2, :])
    ax5.set_facecolor(BGREY)

    all_langs = list(BLEU_TARGETS.keys())
    tgt_vals  = [BLEU_TARGETS[l] for l in all_langs]
    names_all = [LANG_NAMES[l]   for l in all_langs]

    if bleu_rows:
        lang_bleu_map = {}
        for row in bleu_rows:
            lang = row.get("language","es")
            try: score = float(row.get("bleu_score",0))
            except: score = 0.0
            lang_bleu_map.setdefault(lang,[]).append(score)
        avg_scores = [sum(lang_bleu_map.get(l,[0]))/max(len(lang_bleu_map.get(l,[0])),1)
                      for l in all_langs]
        tested     = [l in lang_bleu_map for l in all_langs]
    else:
        avg_scores = [0]*len(all_langs)
        tested     = [False]*len(all_langs)

    x   = np.arange(len(all_langs))
    bw  = 0.35
    colors_all = [LANG_COLORS.get(l, NAVY) for l in all_langs]

    b_tgt  = ax5.bar(x-bw/2, tgt_vals,   width=bw, label="Target BLEU",
                     color=LGREY, edgecolor=MUTED, linewidth=1, zorder=3)
    b_act  = ax5.bar(x+bw/2, avg_scores, width=bw, label="Achieved BLEU",
                     color=[c if t else "#CCCCCC" for c,t in zip(colors_all,tested)],
                     zorder=3, alpha=0.88)

    for i, (tgt, avg, is_tested) in enumerate(zip(tgt_vals, avg_scores, tested)):
        ax5.text(x[i]-bw/2, tgt+0.5, f"{tgt:.0f}%",
                 ha="center", va="bottom", fontsize=9, color=MUTED)
        if is_tested:
            c = MINT if avg >= tgt else CORAL
            ax5.text(x[i]+bw/2, avg+0.5, f"{avg:.1f}%",
                     ha="center", va="bottom", fontsize=9,
                     fontweight="bold", color=c)
        else:
            ax5.text(x[i]+bw/2, 2, "not\ntested", ha="center",
                     va="bottom", fontsize=8, color=MUTED)

    ax5.set_xticks(x)
    ax5.set_xticklabels(names_all, fontsize=10)
    ax5.set_ylabel("BLEU Score (%)", fontsize=10)
    ax5.set_title("All Languages — Target vs Achieved BLEU  (grey = not yet tested)",
                  fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax5.set_ylim(0, 105)
    ax5.legend(loc="upper right", fontsize=9)
    ax5.grid(axis="y", alpha=0.25, zorder=0)
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)

    # ── Save ──────────────────────────────────────────────────────────
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [DASHBOARD] Report saved → {output_path}")
    return output_path


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wearable AI Audio Translator — Performance Dashboard"
    )
    parser.add_argument("--demo", action="store_true",
        help="Generate dashboard with sample demo data")
    parser.add_argument("--out", default="performance_report",
        help="Output filename without extension (saved to docs/dashboard/)")
    args = parser.parse_args()

    out_path = f"docs/dashboard/{args.out}.png"

    print("=" * 65)
    print("  WEARABLE AI AUDIO TRANSLATOR — PERFORMANCE DASHBOARD")
    print("=" * 65)

    if args.demo:
        print("  Mode: DEMO — using generated sample data")
        latency_rows, bleu_rows = make_demo_data()
    else:
        print(f"  Reading CSVs from {RESULTS_DIR}/...")
        latency_rows = load_latency_results()
        bleu_rows    = load_bleu_results()
        print(f"  Latency rows found : {len(latency_rows)}")
        print(f"  BLEU rows found    : {len(bleu_rows)}")

        if not latency_rows and not bleu_rows:
            print("\n  No CSV data found. Running in demo mode instead.")
            print("  Run test scripts first to get real data:")
            print("  → python hub/cloud/latency_profiler.py --demo")
            print("  → python hub/cloud/test_google_translate.py")
            print("\n  Generating demo dashboard...")
            latency_rows, bleu_rows = make_demo_data()

    print("\n  Generating dashboard...")
    path = generate_dashboard(latency_rows, bleu_rows, out_path)

    print()
    print("=" * 65)
    print(f"  Done! Open this file to view your dashboard:")
    print(f"  {os.path.abspath(path)}")
    print("=" * 65)
