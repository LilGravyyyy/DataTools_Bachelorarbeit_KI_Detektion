"""
Visualisierung der quartalsweisen Durchschnittswerte für PPL, GLTR und Binoculars.
Erzeugt 3 separate PNG-Dateien mit Liniendiagrammen.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "scores_quarterly.csv"
OUT_DIR = BASE_DIR

df = pd.read_csv(CSV_PATH)

# X-Achse: Quartale als Strings
quartale = df["quartal"]
x = range(len(quartale))

# --- Gemeinsame Plot-Einstellungen ---
def setup_ax(ax, ylabel, title):
    ax.set_xlabel("Quartal")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(list(x))
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

# --- 1. Perplexität (ppl_median_mean) ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, df["ppl_median_mean"], marker="o", markersize=3, linewidth=1.2,
        color="#2563eb", label="Ø Perplexität (Median pro Rede)")
setup_ax(ax, "Perplexität", "Durchschnittliche Perplexität pro Quartal")
fig.tight_layout()
fig.savefig(OUT_DIR / "ppl_quarterly.png", dpi=200)
plt.close(fig)
print("Saved ppl_quarterly.png")

# --- 2. GLTR Top-10-Fraktion (gltr_top10_frac_mean) ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, df["gltr_top10_frac_mean"], marker="o", markersize=3, linewidth=1.2,
        color="#16a34a", label="Ø GLTR Top-10-Fraktion")
setup_ax(ax, "Top-10-Fraktion", "Durchschnittliche GLTR Top-10-Fraktion pro Quartal")
fig.tight_layout()
fig.savefig(OUT_DIR / "gltr_quarterly.png", dpi=200)
plt.close(fig)
print("Saved gltr_quarterly.png")

# --- 3. Binoculars Score (bino_score_mean) ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, df["bino_score_mean"], marker="o", markersize=3, linewidth=1.2,
        color="#dc2626", label="Ø Binoculars Score")
setup_ax(ax, "Binoculars Score", "Durchschnittlicher Binoculars Score pro Quartal")
fig.tight_layout()
fig.savefig(OUT_DIR / "bino_quarterly.png", dpi=200)
plt.close(fig)
print("Saved bino_quarterly.png")
