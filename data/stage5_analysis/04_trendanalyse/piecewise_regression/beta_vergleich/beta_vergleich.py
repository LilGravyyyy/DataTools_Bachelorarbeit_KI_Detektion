"""
Beta-Vergleich der Piecewise-Regression-Segmente.

Erstellt eine CSV-Tabelle, die für jeden Score die Steigungen (β) beider
Segmente gegenüberstellt. Dient dazu zu zeigen, dass bei Binoculars und
GLTR kein substanzieller Bruch vorliegt (Verhältnis ≈ 1).
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

# ── Pfade ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
QUARTERLY_CSV = (
    BASE_DIR.parents[2]
    / "03_quartalsaggregation"
    / "scores_quarterly.csv"
)
OUT_DIR = BASE_DIR

# ── Daten laden ────────────────────────────────────────────────────────
df = pd.read_csv(QUARTERLY_CSV)
n = len(df)
t = np.arange(1, n + 1)
w = df["n_speeches"].values
quartale = df["quartal"].values

SCORES = [
    ("ppl_median_mean", "Perplexität (Median)"),
    ("bino_score_mean", "Binoculars Score"),
    ("gltr_top10_frac_mean", "GLTR Top-10-Fraktion"),
]

MIN_SEG = 4
rows = []

for col, label in SCORES:
    y = df[col].values

    best_bp, best_wrss = None, np.inf
    best_f1, best_f2 = None, None

    for bp in range(MIN_SEG, n - MIN_SEG):
        m1 = np.arange(n) < bp
        m2 = ~m1

        f1 = sm.WLS(y[m1], sm.add_constant(t[m1]), weights=w[m1]).fit()
        f2 = sm.WLS(y[m2], sm.add_constant(t[m2]), weights=w[m2]).fit()
        wrss = np.sum(w[m1] * f1.resid**2) + np.sum(w[m2] * f2.resid**2)

        if wrss < best_wrss:
            best_wrss = wrss
            best_bp = bp
            best_f1, best_f2 = f1, f2

    beta1 = best_f1.params[1]
    beta2 = best_f2.params[1]

    rows.append({
        "Score": label,
        "Breakpoint": quartale[best_bp],
        "Segment_1": f"{quartale[0]}–{quartale[best_bp - 1]}",
        "Beta_Segment_1": round(beta1, 6),
        "Segment_2": f"{quartale[best_bp]}–{quartale[-1]}",
        "Beta_Segment_2": round(beta2, 6),
        "Differenz_abs": round(abs(beta1 - beta2), 6),
        "Verhaeltnis_Beta1_Beta2": round(beta1 / beta2 if beta2 != 0 else float("inf"), 2),
        "R2_Segment_1": round(best_f1.rsquared, 4),
        "R2_Segment_2": round(best_f2.rsquared, 4),
        "p_Beta_Segment_1": f"{best_f1.pvalues[1]:.2e}",
        "p_Beta_Segment_2": f"{best_f2.pvalues[1]:.2e}",
        "n_Segment_1": best_bp,
        "n_Segment_2": n - best_bp,
    })

summary = pd.DataFrame(rows)
out_path = OUT_DIR / "piecewise_beta_vergleich.csv"
summary.to_csv(out_path, index=False)

print(summary.to_string(index=False))
print(f"\nSaved {out_path.name}")
