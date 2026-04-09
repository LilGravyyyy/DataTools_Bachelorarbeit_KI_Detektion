"""
Streudiagramme: Detektor-Scores aller Reden über den Zeitverlauf.
Jeweils ein separates Bild für ppl_median, gltr_top10_frac und bino_score.
Quelle: detector_scores.ndjson  |  Filter: 380–7 590 Wörter
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

# ── Konfiguration ───────────────────────────────────────────────────
MIN_WORDS = 380
MAX_WORDS = 7_590

SCORES = [
    ("ppl_median", "PPL (Median-Perplexity)"),
    ("gltr_top10_frac", "GLTR (Top-10-Anteil)"),
    ("bino_score", "Binoculars-Score"),
]

# ── Daten laden ──────────────────────────────────────────────────────
DATA = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"

dates: list[datetime] = []
scores: dict[str, list[float]] = {key: [] for key, _ in SCORES}

with open(DATA, encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        wc = rec["word_count"]
        if not (MIN_WORDS <= wc <= MAX_WORDS):
            continue
        dates.append(datetime.strptime(rec["datum"], "%Y-%m-%d"))
        for key, _ in SCORES:
            scores[key].append(rec[key])

dates_arr = np.array(dates)
print(f"Reden im Bereich {MIN_WORDS}–{MAX_WORDS} Wörter: {len(dates_arr):,}")

# ── Plots ────────────────────────────────────────────────────────────
OUT_DIR = Path(__file__).resolve().parent

for key, label in SCORES:
    vals = np.array(scores[key])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.scatter(dates_arr, vals, s=6, alpha=0.3, color="#4C72B0", edgecolors="none")

    ax.set_xlabel("Datum", fontsize=12)
    ax.set_ylabel(label, fontsize=12)
    ax.set_title(f"{label} aller Reden ({MIN_WORDS}–{MAX_WORDS} Wörter)", fontsize=14)

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out = OUT_DIR / f"streu_{key}.png"
    fig.savefig(out, dpi=200)
    print(f"Gespeichert: {out}")
    plt.show()
