"""
Visualisierung der quartalsweisen Durchschnittswerte für PPL, GLTR und Binoculars
mit Standardfehler-Band (SE = std / sqrt(n)).
Erzeugt 3 separate PNG-Dateien mit Liniendiagrammen + SE-Band.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR.parent / "scores_quarterly.csv"
OUT_DIR = BASE_DIR

df = pd.read_csv(CSV_PATH)

# X-Achse: Quartale als Strings
quartale = df["quartal"]
x = range(len(quartale))

# Standardfehler berechnen: SE = std / sqrt(n)
sqrt_n = np.sqrt(df["n_speeches"])
df["ppl_median_se"] = df["ppl_median_std"] / sqrt_n
df["gltr_top10_frac_se"] = df["gltr_top10_frac_std"] / sqrt_n
df["bino_score_se"] = df["bino_score_std"] / sqrt_n


# --- Gemeinsame Plot-Einstellungen ---
def setup_ax(ax, ylabel, title):
    ax.set_xlabel("Quartal")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(list(x))
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()


def plot_with_se(ax, x, mean, se, color, label):
    """Zeichnet Linie mit Standardfehler-Band."""
    ax.plot(x, mean, marker="o", markersize=3, linewidth=1.2,
            color=color, label=label)
    ax.fill_between(x, mean - se, mean + se,
                     color=color, alpha=0.25, label=f"{label} ±SE")


# --- 1. Perplexität (ppl_median_mean ± SE) ---
fig, ax = plt.subplots(figsize=(12, 5))
plot_with_se(ax, list(x), df["ppl_median_mean"], df["ppl_median_se"],
             "#2563eb", "Ø Perplexität (Median pro Rede)")
setup_ax(ax, "Perplexität", "Durchschnittliche Perplexität pro Quartal (±SE)")
fig.tight_layout()
fig.savefig(OUT_DIR / "ppl_quarterly_se.png", dpi=200)
plt.close(fig)
print("Saved ppl_quarterly_se.png")

# --- 2. GLTR Top-10-Fraktion (gltr_top10_frac_mean ± SE) ---
fig, ax = plt.subplots(figsize=(12, 5))
plot_with_se(ax, list(x), df["gltr_top10_frac_mean"], df["gltr_top10_frac_se"],
             "#16a34a", "Ø GLTR Top-10-Fraktion")
setup_ax(ax, "Top-10-Fraktion", "Durchschnittliche GLTR Top-10-Fraktion pro Quartal (±SE)")
fig.tight_layout()
fig.savefig(OUT_DIR / "gltr_quarterly_se.png", dpi=200)
plt.close(fig)
print("Saved gltr_quarterly_se.png")

# --- 3. Binoculars Score (bino_score_mean ± SE) ---
fig, ax = plt.subplots(figsize=(12, 5))
plot_with_se(ax, list(x), df["bino_score_mean"], df["bino_score_se"],
             "#dc2626", "Ø Binoculars Score")
setup_ax(ax, "Binoculars Score", "Durchschnittlicher Binoculars Score pro Quartal (±SE)")
fig.tight_layout()
fig.savefig(OUT_DIR / "bino_quarterly_se.png", dpi=200)
plt.close(fig)
print("Saved bino_quarterly_se.png")
