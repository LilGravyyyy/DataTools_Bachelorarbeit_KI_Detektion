"""
Histogramm: Verteilung der Reden nach Wortanzahl (379,5–7590 Wörter).
Quelle: detector_scores.ndjson
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Konfiguration ───────────────────────────────────────────────────
MIN_WORDS = 380
MAX_WORDS = 7_590

# ── Daten laden ──────────────────────────────────────────────────────
DATA = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"

word_counts: list[int] = []
with open(DATA, encoding="utf-8") as f:
    for line in f:
        wc = json.loads(line)["word_count"]
        if MIN_WORDS <= wc <= MAX_WORDS:
            word_counts.append(wc)

wc = np.array(word_counts)
print(f"Reden im Bereich {MIN_WORDS}–{MAX_WORDS} Wörter: {len(wc):,}")
print(f"Min: {wc.min()}, Max: {wc.max()}, Median: {int(np.median(wc))}, Mean: {int(wc.mean())}")

# ── Plot ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))

bins = np.arange(MIN_WORDS, MAX_WORDS + 100, 100)  # 100er-Schritte
ax.hist(wc, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.4)

ax.set_xlabel("Wortanzahl pro Rede", fontsize=12)
ax.set_ylabel("Anzahl Reden", fontsize=12)
ax.set_title(f"Verteilung der Reden nach Wortanzahl ({MIN_WORDS}–{MAX_WORDS})", fontsize=14)

ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(100))

# Median-Linie
median = int(np.median(wc))
ax.axvline(median, color="red", linestyle="--", linewidth=1.2, label=f"Median = {median}")
ax.legend(fontsize=10)

ax.set_xlim(0, MAX_WORDS + 200)
plt.tight_layout()

out = Path(__file__).resolve().parent / f"verteilung_reden_{MIN_WORDS}_{MAX_WORDS}.png"
fig.savefig(out, dpi=200)
print(f"Gespeichert: {out}")
plt.show()
