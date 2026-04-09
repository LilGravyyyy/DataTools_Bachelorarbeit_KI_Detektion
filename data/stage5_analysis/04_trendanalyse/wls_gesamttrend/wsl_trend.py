"""
WLS-Trendanalyse (Weighted Least Squares) für quartalsweise Detector-Scores.

Berechnet für jeden Score eine gewichtete lineare Trendlinie:
    min  Σ  n_speeches_j · (Score_j - (α + β · t_j))²

Gewichte = n_speeches (Anzahl Reden pro Quartal).
Ergebnis: Eine Gerade (Trendlinie) pro Score mit Steigung β und Achsenabschnitt α.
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
OUT_DIR = BASE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Daten laden ────────────────────────────────────────────────────────
df = pd.read_csv(QUARTERLY_CSV)
n = len(df)

t = np.arange(1, n + 1)               # Zeitindex 1 … 33
weights = df["n_speeches"].values      # Gewichte

# Scores, die analysiert werden sollen
SCORES = {
    "ppl_median_mean": {
        "label": "Perplexität (Median)",
        "color": "#2563eb",
        "ylabel": "Perplexität",
    },
    "gltr_top10_frac_mean": {
        "label": "GLTR Top-10-Fraktion",
        "color": "#16a34a",
        "ylabel": "Top-10-Fraktion",
    },
    "bino_score_mean": {
        "label": "Binoculars Score",
        "color": "#dc2626",
        "ylabel": "Binoculars Score",
    },
}

# ── WLS pro Score ──────────────────────────────────────────────────────
X = sm.add_constant(t)  # [1, t] → liefert α und β

results = {}

for col, meta in SCORES.items():
    y = df[col].values
    model = sm.WLS(y, X, weights=weights)
    fit = model.fit()

    alpha, beta = fit.params
    r2 = fit.rsquared
    p_alpha, p_beta = fit.pvalues

    results[col] = {
        "alpha": alpha,
        "beta": beta,
        "r2": r2,
        "p_beta": p_beta,
        "fit": fit,
    }

    # Ergebnisse ausgeben
    print(f"\n{'='*60}")
    print(f"  {meta['label']}")
    print(f"{'='*60}")
    print(f"  α (Achsenabschnitt) = {alpha:.6f}")
    print(f"  β (Steigung/Quartal) = {beta:.6f}")
    print(f"  R²                   = {r2:.4f}")
    print(f"  p-Wert (β)           = {p_beta:.2e}")
    print(f"  Trendlinie: Score = {alpha:.4f} + {beta:.6f} · t")

# ── Plots ──────────────────────────────────────────────────────────────
quartale = df["quartal"].values

for col, meta in SCORES.items():
    y = df[col].values
    r = results[col]
    trend = r["alpha"] + r["beta"] * t

    fig, ax = plt.subplots(figsize=(13, 5))

    # Datenpunkte
    ax.scatter(t, y, s=weights / weights.max() * 120, alpha=0.5,
               color=meta["color"], label="Quartalsdurchschnitt (Größe ~ n_speeches)")

    # WLS-Trendlinie
    ax.plot(t, trend, linewidth=2, color=meta["color"], linestyle="--",
            label=f"WLS-Trend: β={r['beta']:.6f}, p={r['p_beta']:.2e}")

    ax.set_xlabel("Quartal")
    ax.set_ylabel(meta["ylabel"])
    ax.set_title(f"WLS-Trendlinie – {meta['label']}")
    ax.set_xticks(t)
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = OUT_DIR / f"wls_trend_{col}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved {out_path.name}")

# ── Zusammenfassung als CSV ────────────────────────────────────────────
summary = pd.DataFrame([
    {
        "score": col,
        "alpha": results[col]["alpha"],
        "beta": results[col]["beta"],
        "r_squared": results[col]["r2"],
        "p_value_beta": results[col]["p_beta"],
    }
    for col in SCORES
])
summary_path = OUT_DIR / "wls_trend_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"\nSaved {summary_path.name}")
