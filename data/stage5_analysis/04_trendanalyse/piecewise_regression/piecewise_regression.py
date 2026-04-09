"""
Piecewise WLS-Regression (1 Breakpoint) für quartalsweise Detector-Scores.

Findet für jeden Score den optimalen Breakpoint, an dem sich der WLS-Trend
abflacht, indem für alle möglichen Breakpoints zwei WLS-Geraden gefittet
und der Breakpoint mit dem niedrigsten gewichteten RSS gewählt wird.

Ergebnis: Kombinierter Plot (3 Subplots) + Einzel-Plots + CSV-Zusammenfassung.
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
t = np.arange(1, n + 1)
weights = df["n_speeches"].values
quartale = df["quartal"].values

# ── Scores ─────────────────────────────────────────────────────────────
SCORES = [
    ("ppl_median_mean", "Perplexität (Median)", "#93c5fd", "#1d4ed8", "Perplexität"),
    ("bino_score_mean", "Binoculars Score", "#fca5a5", "#b91c1c", "Binoculars Score"),
    ("gltr_top10_frac_mean", "GLTR Top-10-Fraktion", "#86efac", "#15803d", "Top-10-Fraktion"),
]

# ── Piecewise-Regression: optimalen Breakpoint finden ─────────────────
MIN_SEG = 4  # Mindestens 4 Quartale pro Segment


def find_best_breakpoint(t, y, w):
    """
    Testet alle möglichen Breakpoints und gibt den mit dem
    niedrigsten gewichteten RSS zurück.
    Der Breakpoint teilt die Daten in [0..bp_idx-1] und [bp_idx..n-1].
    """
    best_bp = None
    best_wrss = np.inf
    best_fits = None

    for bp_idx in range(MIN_SEG, len(t) - MIN_SEG):
        mask1 = np.arange(len(t)) < bp_idx
        mask2 = ~mask1

        t1, y1, w1 = t[mask1], y[mask1], w[mask1]
        t2, y2, w2 = t[mask2], y[mask2], w[mask2]

        X1 = sm.add_constant(t1)
        X2 = sm.add_constant(t2)

        fit1 = sm.WLS(y1, X1, weights=w1).fit()
        fit2 = sm.WLS(y2, X2, weights=w2).fit()

        wrss = np.sum(w1 * fit1.resid**2) + np.sum(w2 * fit2.resid**2)

        if wrss < best_wrss:
            best_wrss = wrss
            best_bp = bp_idx
            best_fits = (fit1, fit2)

    return best_bp, best_wrss, best_fits


results = {}

for col, label, c1, c2, ylabel in SCORES:
    y = df[col].values
    bp_idx, wrss, (fit1, fit2) = find_best_breakpoint(t, y, weights)

    alpha1, beta1 = fit1.params
    alpha2, beta2 = fit2.params

    ratio_beta = beta1 / beta2 if beta2 != 0 else np.nan

    results[col] = {
        "bp_idx": bp_idx,
        "bp_quartal": quartale[bp_idx],      # erstes Quartal von Segment 2
        "bp_t": t[bp_idx],
        "wrss": wrss,
        "ratio_beta": ratio_beta,
        "seg1": {"alpha": alpha1, "beta": beta1, "r2": fit1.rsquared,
                 "p_beta": fit1.pvalues[1], "n": bp_idx},
        "seg2": {"alpha": alpha2, "beta": beta2, "r2": fit2.rsquared,
                 "p_beta": fit2.pvalues[1], "n": len(t) - bp_idx},
    }

    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    print(f"  Breakpoint bei: {quartale[bp_idx]}  (Quartal-Index {bp_idx + 1})")
    print(f"  Segment 1 ({quartale[0]} – {quartale[bp_idx - 1]}): "
          f"β = {beta1:.6f}, R² = {fit1.rsquared:.4f}, p = {fit1.pvalues[1]:.2e}")
    print(f"  Segment 2 ({quartale[bp_idx]} – {quartale[-1]}): "
          f"β = {beta2:.6f}, R² = {fit2.rsquared:.4f}, p = {fit2.pvalues[1]:.2e}")

# ── Kombinierter Plot (3 Subplots) ────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

for ax, (col, label, c1, c2, ylabel) in zip(axes, SCORES):
    y = df[col].values
    r = results[col]
    bp = r["bp_idx"]

    mask1 = np.arange(n) < bp
    mask2 = ~mask1

    # Datenpunkte
    ax.scatter(t[mask1], y[mask1],
               s=weights[mask1] / weights.max() * 120,
               alpha=0.5, color=c1, label=f"Segment 1 ({quartale[0]}–{quartale[bp - 1]})")
    ax.scatter(t[mask2], y[mask2],
               s=weights[mask2] / weights.max() * 120,
               alpha=0.5, color=c2, label=f"Segment 2 ({quartale[bp]}–{quartale[-1]})")

    # Trendlinien
    t1, t2 = t[mask1], t[mask2]
    s1, s2 = r["seg1"], r["seg2"]

    ax.plot(t1, s1["alpha"] + s1["beta"] * t1,
            lw=2, ls="--", color=c1,
            label=f"Trend 1: β={s1['beta']:.6f}")
    ax.plot(t2, s2["alpha"] + s2["beta"] * t2,
            lw=2, ls="--", color=c2,
            label=f"Trend 2: β={s2['beta']:.6f}")

    # Vertikale Linie am Breakpoint
    ax.axvline(x=bp + 0.5, color="gray", ls=":", lw=1.5,
               label=f"Breakpoint: {r['bp_quartal']}")

    ax.set_ylabel(ylabel)
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(fontsize=7, ncol=2, loc="upper left")

# X-Achse nur unten
axes[-1].set_xticks(t)
axes[-1].set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
axes[-1].set_xlabel("Quartal")

fig.suptitle("Piecewise WLS-Regression – Breakpoint-Analyse (alle Scores)",
             fontsize=12, fontweight="bold")
fig.tight_layout()

out_combined = OUT_DIR / "combined_piecewise_regression.png"
fig.savefig(out_combined, dpi=200)
plt.close(fig)
print(f"\nSaved {out_combined.name}")

# ── Einzel-Plots ──────────────────────────────────────────────────────
for col, label, c1, c2, ylabel in SCORES:
    y = df[col].values
    r = results[col]
    bp = r["bp_idx"]

    mask1 = np.arange(n) < bp
    mask2 = ~mask1

    fig, ax = plt.subplots(figsize=(13, 5))

    # Datenpunkte
    ax.scatter(t[mask1], y[mask1],
               s=weights[mask1] / weights.max() * 120,
               alpha=0.5, color=c1,
               label=f"Segment 1 ({quartale[0]}–{quartale[bp - 1]})")
    ax.scatter(t[mask2], y[mask2],
               s=weights[mask2] / weights.max() * 120,
               alpha=0.5, color=c2,
               label=f"Segment 2 ({quartale[bp]}–{quartale[-1]})")

    # Trendlinien
    t1, t2 = t[mask1], t[mask2]
    s1, s2 = r["seg1"], r["seg2"]

    ax.plot(t1, s1["alpha"] + s1["beta"] * t1,
            lw=2, ls="--", color=c1,
            label=f"Trend 1: β={s1['beta']:.6f}")
    ax.plot(t2, s2["alpha"] + s2["beta"] * t2,
            lw=2, ls="--", color=c2,
            label=f"Trend 2: β={s2['beta']:.6f}")

    # Vertikale Linie am Breakpoint
    ax.axvline(x=bp + 0.5, color="gray", ls=":", lw=1.5,
               label=f"Breakpoint: {r['bp_quartal']}")

    ax.set_xlabel("Quartal")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Piecewise WLS-Regression – {label}")
    ax.set_xticks(t)
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = OUT_DIR / f"piecewise_regression_{col}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.name}")

# ── Zusammenfassung als CSV ───────────────────────────────────────────
rows = []
for col, label, *_ in SCORES:
    r = results[col]
    rows.append({
        "score": col,
        "breakpoint_quartal": r["bp_quartal"],
        "breakpoint_t": r["bp_t"],
        "seg1_alpha": r["seg1"]["alpha"],
        "seg1_beta": r["seg1"]["beta"],
        "seg1_r2": r["seg1"]["r2"],
        "seg1_p_beta": r["seg1"]["p_beta"],
        "seg1_n": r["seg1"]["n"],
        "seg2_alpha": r["seg2"]["alpha"],
        "seg2_beta": r["seg2"]["beta"],
        "seg2_r2": r["seg2"]["r2"],
        "seg2_p_beta": r["seg2"]["p_beta"],
        "seg2_n": r["seg2"]["n"],
        "ratio_beta1_beta2": r["ratio_beta"],
    })

summary = pd.DataFrame(rows)
summary_path = OUT_DIR / "piecewise_regression_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"\nSaved {summary_path.name}")
