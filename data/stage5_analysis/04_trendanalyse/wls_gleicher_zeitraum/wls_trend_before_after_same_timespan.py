"""
WLS-Trendanalyse vor und nach ChatGPT – gleiche Anzahl Quartale.

Nach ChatGPT:  2023Q1 – 2026Q1  (13 Quartale)
Vor ChatGPT:   2019Q4 – 2022Q4  (13 Quartale)

Gewichte = n_speeches (Anzahl Reden pro Quartal).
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
t = np.arange(1, n + 1)  # Zeitindex 1 … 33
weights = df["n_speeches"].values

# ── Cutoff & gleiche Zeitspanne ────────────────────────────────────────
# Nach ChatGPT: 2023Q1–2026Q1 = Index 20–32 (13 Quartale)
# Vor ChatGPT:  2019Q4–2022Q4 = Index 7–19  (13 Quartale)
N_AFTER = n - 20  # = 13
IDX_BEFORE_START = 20 - N_AFTER  # = 7

mask_before = (np.arange(n) >= IDX_BEFORE_START) & (np.arange(n) < 20)
mask_after = np.arange(n) >= 20

print(f"Vor ChatGPT:  {df['quartal'].values[mask_before][0]} – "
      f"{df['quartal'].values[mask_before][-1]}  "
      f"({mask_before.sum()} Quartale)")
print(f"Nach ChatGPT: {df['quartal'].values[mask_after][0]} – "
      f"{df['quartal'].values[mask_after][-1]}  "
      f"({mask_after.sum()} Quartale)")

# ── Scores ─────────────────────────────────────────────────────────────
SCORES = {
    "ppl_median_mean": {
        "label": "Perplexität (Median)",
        "color_before": "#93c5fd",
        "color_after": "#1d4ed8",
        "ylabel": "Perplexität",
    },
    "gltr_top10_frac_mean": {
        "label": "GLTR Top-10-Fraktion",
        "color_before": "#86efac",
        "color_after": "#15803d",
        "ylabel": "Top-10-Fraktion",
    },
    "bino_score_mean": {
        "label": "Binoculars Score",
        "color_before": "#fca5a5",
        "color_after": "#b91c1c",
        "ylabel": "Binoculars Score",
    },
}

# ── WLS pro Score und Periode ──────────────────────────────────────────
results = {}

for col, meta in SCORES.items():
    y = df[col].values
    res = {}

    for period, mask, label in [
        ("before", mask_before, "Vor ChatGPT"),
        ("after", mask_after, "Nach ChatGPT"),
    ]:
        t_sub = t[mask]
        y_sub = y[mask]
        w_sub = weights[mask]

        X_sub = sm.add_constant(t_sub)
        model = sm.WLS(y_sub, X_sub, weights=w_sub)
        fit = model.fit()

        alpha, beta = fit.params
        r2 = fit.rsquared
        p_beta = fit.pvalues[1]

        res[period] = {
            "alpha": alpha,
            "beta": beta,
            "r2": r2,
            "p_beta": p_beta,
            "t_sub": t_sub,
        }

        print(f"\n{'='*60}")
        print(f"  {meta['label']} – {label}")
        print(f"{'='*60}")
        print(f"  α (Achsenabschnitt) = {alpha:.6f}")
        print(f"  β (Steigung/Quartal) = {beta:.6f}")
        print(f"  R²                   = {r2:.4f}")
        print(f"  p-Wert (β)           = {p_beta:.2e}")
        print(f"  Trendlinie: Score = {alpha:.4f} + {beta:.6f} · t")

    results[col] = res

# ── Plots ──────────────────────────────────────────────────────────────
quartale = df["quartal"].values
# Nur die relevanten Quartale plotten (Index 7–32)
plot_mask = np.arange(n) >= IDX_BEFORE_START
t_plot = t[plot_mask]
quartale_plot = quartale[plot_mask]

for col, meta in SCORES.items():
    y = df[col].values
    r = results[col]

    fig, ax = plt.subplots(figsize=(13, 5))

    # Datenpunkte – vor ChatGPT
    ax.scatter(
        t[mask_before], y[mask_before],
        s=weights[mask_before] / weights.max() * 120,
        alpha=0.5, color=meta["color_before"],
        label="Vor ChatGPT (Quartalsdurchschnitt)",
    )

    # Datenpunkte – nach ChatGPT
    ax.scatter(
        t[mask_after], y[mask_after],
        s=weights[mask_after] / weights.max() * 120,
        alpha=0.5, color=meta["color_after"],
        label="Nach ChatGPT (Quartalsdurchschnitt)",
    )

    # Trendlinie VOR ChatGPT
    rb = r["before"]
    t_b = rb["t_sub"]
    trend_b = rb["alpha"] + rb["beta"] * t_b
    ax.plot(
        t_b, trend_b, linewidth=2, color=meta["color_before"], linestyle="--",
        label=f"Trend vor ChatGPT: β={rb['beta']:.6f}",
    )

    # Trendlinie NACH ChatGPT
    ra = r["after"]
    t_a = ra["t_sub"]
    trend_a = ra["alpha"] + ra["beta"] * t_a
    ax.plot(
        t_a, trend_a, linewidth=2, color=meta["color_after"], linestyle="--",
        label=f"Trend nach ChatGPT: β={ra['beta']:.6f}",
    )

    # Vertikale Linie am Cutoff
    cutoff_x = 20.5  # zwischen 2022Q4 und 2023Q1
    ax.axvline(x=cutoff_x, color="gray", linestyle=":", linewidth=1.5,
               label="ChatGPT-Release (01.01.2023)")

    ax.set_xlabel("Quartal")
    ax.set_ylabel(meta["ylabel"])
    ax.set_title(f"WLS-Trendlinie vor/nach ChatGPT (je 13 Quartale) – {meta['label']}")
    ax.set_xticks(t_plot)
    ax.set_xticklabels(quartale_plot, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = OUT_DIR / f"wls_trend_before_after_{col}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved {out_path.name}")

# ── Zusammenfassung als CSV ────────────────────────────────────────────
rows = []
for col in SCORES:
    for period in ("before", "after"):
        r = results[col][period]
        rows.append({
            "score": col,
            "period": period,
            "alpha": r["alpha"],
            "beta": r["beta"],
            "r_squared": r["r2"],
            "p_value_beta": r["p_beta"],
        })

summary = pd.DataFrame(rows)
summary_path = OUT_DIR / "wls_trend_before_after_same_timespan_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"\nSaved {summary_path.name}")
