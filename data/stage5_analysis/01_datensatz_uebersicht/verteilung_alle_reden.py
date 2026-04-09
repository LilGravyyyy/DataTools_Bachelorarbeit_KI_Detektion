"""
Histogramm: Verteilung ALLER Reden nach Wortanzahl.
Valider Bereich (380–7590 Wörter) wird mit grünen Linien markiert.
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
        word_counts.append(wc)

wc = np.array(word_counts)
n_total = len(wc)
n_valid = int(np.sum((wc >= MIN_WORDS) & (wc <= MAX_WORDS)))
n_outside = n_total - n_valid

print(f"Reden gesamt: {n_total:,}")
print(f"Im validen Bereich ({MIN_WORDS}–{MAX_WORDS}): {n_valid:,} ({n_valid/n_total*100:.1f} %)")
print(f"Außerhalb: {n_outside:,} ({n_outside/n_total*100:.1f} %)")
print(f"Min: {wc.min()}, Max: {wc.max()}, Median: {int(np.median(wc))}")

# ── Plot ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5.5))

# Bins: feinere Auflösung bis 1000, dann gröber
bins = np.arange(0, int(wc.max()) + 200, 100)
ax.hist(wc, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.3)

# Grüne Linien für validen Bereich
ax.axvline(MIN_WORDS, color="#2ca02c", linestyle="-", linewidth=2.0,
           label=f"Minimum = {MIN_WORDS:,} Wörter")
ax.axvline(MAX_WORDS, color="#2ca02c", linestyle="-", linewidth=2.0,
           label=f"Maximum = {MAX_WORDS:,} Wörter")

# Bereich zwischen den Linien leicht grün hinterlegen
ax.axvspan(MIN_WORDS, MAX_WORDS, alpha=0.07, color="#2ca02c")

# Beschriftungen an den Rändern der grünen Linien
y_top = ax.get_ylim()[1]
ax.text(MIN_WORDS, y_top * 0.95, f"  {MIN_WORDS:,}",
        color="#2ca02c", fontsize=10, fontweight="bold",
        ha="left", va="top")
ax.text(MAX_WORDS, y_top * 0.95, f"{MAX_WORDS:,}  ",
        color="#2ca02c", fontsize=10, fontweight="bold",
        ha="right", va="top")

# Annotation: Anzahl im validen Bereich
ax.annotate(
    f"Valider Bereich\n{n_valid:,} von {n_total:,} Reden\n({n_valid/n_total*100:.1f} %)",
    xy=((MIN_WORDS + MAX_WORDS) / 2, y_top * 0.75),
    fontsize=10, ha="center", va="top",
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#2ca02c", alpha=0.9),
)

ax.set_xlabel("Wortanzahl pro Rede", fontsize=12)
ax.set_ylabel("Anzahl Reden", fontsize=12)
ax.set_title("Verteilung aller Reden nach Wortanzahl", fontsize=14)

ax.xaxis.set_major_locator(ticker.MultipleLocator(1000))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(500))

ax.legend(fontsize=10, loc="upper right")

# X-Achse begrenzen – Ausreißer jenseits 12 000 sind extrem selten
x_limit = 12_000
n_beyond = int(np.sum(wc > x_limit))
ax.set_xlim(0, x_limit)
if n_beyond > 0:
    ax.text(x_limit * 0.98, y_top * 0.55,
            f"+ {n_beyond:,} Reden\n> {x_limit:,} Wörter\n(nicht dargestellt)",
            fontsize=8, ha="right", va="top", color="grey", style="italic")

plt.tight_layout()

out = Path(__file__).resolve().parent / "verteilung_alle_reden.png"
fig.savefig(out, dpi=200)
print(f"Gespeichert: {out}")
plt.show()
