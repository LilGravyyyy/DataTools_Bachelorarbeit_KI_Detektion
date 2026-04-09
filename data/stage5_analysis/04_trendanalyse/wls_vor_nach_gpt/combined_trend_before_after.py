"""
Kombinierter WLS-Trend-Plot vor/nach ChatGPT – alle 3 Scores als Subplots.
Vor ChatGPT:  2018Q1 – 2022Q4  (20 Quartale)
Nach ChatGPT: 2023Q1 – 2026Q1  (13 Quartale)
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path

# ── Pfade ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
QUARTERLY_CSV = (
    BASE_DIR.parents[1]
    / "03_quartalsaggregation"
    / "scores_quarterly.csv"
)

# ── Daten laden ────────────────────────────────────────────────────────
df = pd.read_csv(QUARTERLY_CSV)
n = len(df)
t = np.arange(1, n + 1)
weights = df["n_speeches"].values
quartale = df["quartal"].values

# ── Cutoff ─────────────────────────────────────────────────────────────
CUTOFF_IDX = 20
mask_before = np.arange(n) < CUTOFF_IDX
mask_after = ~mask_before

# ── Scores ─────────────────────────────────────────────────────────────
SCORES = [
    ("ppl_median_mean", "Perplexität (Median)", "#93c5fd", "#1d4ed8", "Perplexität"),
    ("bino_score_mean", "Binoculars Score", "#fca5a5", "#b91c1c", "Binoculars Score"),
    ("gltr_top10_frac_mean", "GLTR Top-10-Fraktion", "#86efac", "#15803d", "Top-10-Fraktion"),
]

# ── WLS berechnen ──────────────────────────────────────────────────────
results = {}
for col, *_ in SCORES:
    y = df[col].values
    res = {}
    for period, mask in [("before", mask_before), ("after", mask_after)]:
        t_sub = t[mask]
        X_sub = sm.add_constant(t_sub)
        fit = sm.WLS(y[mask], X_sub, weights=weights[mask]).fit()
        alpha, beta = fit.params
        res[period] = {"alpha": alpha, "beta": beta, "r2": fit.rsquared,
                       "p_beta": fit.pvalues[1], "t_sub": t_sub}
    results[col] = res

# ── Combined Plot ──────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

for ax, (col, label, c_before, c_after, ylabel) in zip(axes, SCORES):
    y = df[col].values
    rb, ra = results[col]["before"], results[col]["after"]

    # Datenpunkte
    ax.scatter(t[mask_before], y[mask_before],
               s=weights[mask_before] / weights.max() * 120,
               alpha=0.5, color=c_before, label="Vor ChatGPT")
    ax.scatter(t[mask_after], y[mask_after],
               s=weights[mask_after] / weights.max() * 120,
               alpha=0.5, color=c_after, label="Nach ChatGPT")

    # Trendlinien
    ax.plot(rb["t_sub"], rb["alpha"] + rb["beta"] * rb["t_sub"],
            lw=2, ls="--", color=c_before,
            label=f"Trend vor: β={rb['beta']:.6f}")
    ax.plot(ra["t_sub"], ra["alpha"] + ra["beta"] * ra["t_sub"],
            lw=2, ls="--", color=c_after,
            label=f"Trend nach: β={ra['beta']:.6f}")

    # Vertikale Linie
    ax.axvline(x=CUTOFF_IDX + 0.5, color="gray", ls=":", lw=1.5,
               label="ChatGPT-Release (01.01.2023)")

    ax.set_ylabel(ylabel)
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(fontsize=7, ncol=3, loc="upper left")

# X-Achse nur unten
axes[-1].set_xticks(t)
axes[-1].set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
axes[-1].set_xlabel("Quartal")

fig.suptitle("WLS-Trendlinien vor/nach ChatGPT – alle Scores", fontsize=12, fontweight="bold")
fig.tight_layout()

out_path = BASE_DIR / "combined_trend_before_after.png"
fig.savefig(out_path, dpi=200)
plt.close(fig)
print(f"Saved {out_path.name}")
