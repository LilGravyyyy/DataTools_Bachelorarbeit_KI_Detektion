"""
Nested Piecewise WLS-Regression auf dem abgeflachten Segment (ab 2020Q2).

Prüft, ob innerhalb des bereits abgeflachten Zeitraums (2020Q2–2026Q1)
ein weiterer Breakpoint existiert – z. B. um den ChatGPT-Release (Ende 2022).

Hintergrund: Die erste Piecewise-Regression zeigte den primären Breakpoint
bei 2020Q2 (COVID). Hier wird untersucht, ob es darin noch einen sekundären
Bruch gibt.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path

# ── Pfade ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
QUARTERLY_CSV = (
    BASE_DIR.parents[2]
    / "03_quartalsaggregation"
    / "scores_quarterly.csv"
)
OUT_DIR = BASE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Daten laden ────────────────────────────────────────────────────────
df = pd.read_csv(QUARTERLY_CSV)
n_full = len(df)
t_full = np.arange(1, n_full + 1)
weights_full = df["n_speeches"].values
quartale_full = df["quartal"].values

# ── Segment 2 aus der ersten Piecewise-Regression (ab 2020Q2, Index 9) ─
# Perplexität und Binoculars hatten Breakpoint bei Index 9 (=2020Q2)
# GLTR hatte Breakpoint bei Index 23 (=2023Q4) – hier nehmen wir trotzdem
# ab 2020Q2, um konsistent alle Scores im selben Fenster zu untersuchen.
SEG2_START = 9  # 0-basierter Index für 2020Q2

df_seg = df.iloc[SEG2_START:].reset_index(drop=True)
n = len(df_seg)
t = t_full[SEG2_START:]          # Originale t-Werte beibehalten
weights = df_seg["n_speeches"].values
quartale = df_seg["quartal"].values

# ── Scores ─────────────────────────────────────────────────────────────
SCORES = [
    ("ppl_median_mean", "Perplexität (Median)", "#93c5fd", "#1d4ed8", "Perplexität"),
    ("bino_score_mean", "Binoculars Score", "#fca5a5", "#b91c1c", "Binoculars Score"),
    ("gltr_top10_frac_mean", "GLTR Top-10-Fraktion", "#86efac", "#15803d", "Top-10-Fraktion"),
]

# ── Piecewise-Regression ──────────────────────────────────────────────
MIN_SEG = 4


def find_best_breakpoint(t, y, w):
    """Findet den optimalen Breakpoint via minimales gewichtetes RSS."""
    best_bp = None
    best_wrss = np.inf
    best_fits = None
    all_wrss = []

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
        all_wrss.append((bp_idx, wrss))

        if wrss < best_wrss:
            best_wrss = wrss
            best_bp = bp_idx
            best_fits = (fit1, fit2)

    return best_bp, best_wrss, best_fits, all_wrss


def wls_single(t, y, w):
    """Einzel-WLS auf dem gesamten Segment (Nullmodell für Vergleich)."""
    X = sm.add_constant(t)
    return sm.WLS(y, X, weights=w).fit()


results = {}

for col, label, c1, c2, ylabel in SCORES:
    y = df_seg[col].values

    # Nullmodell: eine einzige Gerade über das gesamte Segment
    fit_null = wls_single(t, y, weights)
    wrss_null = np.sum(weights * fit_null.resid**2)

    # Piecewise: zwei Geraden
    bp_idx, wrss_pw, (fit1, fit2), all_wrss = find_best_breakpoint(t, y, weights)

    alpha1, beta1 = fit1.params
    alpha2, beta2 = fit2.params

    # F-Test: Ist der Piecewise-Fit signifikant besser als das Nullmodell?
    # Nullmodell: 2 Parameter, Piecewise: 4 Parameter → df1=2, df2=n-4
    df1 = 2
    df2 = n - 4
    f_stat = ((wrss_null - wrss_pw) / df1) / (wrss_pw / df2)
    from scipy.stats import f as f_dist
    p_f = 1 - f_dist.cdf(f_stat, df1, df2)

    results[col] = {
        "bp_idx": bp_idx,
        "bp_quartal": quartale[bp_idx],
        "bp_t": t[bp_idx],
        "wrss_null": wrss_null,
        "wrss_pw": wrss_pw,
        "f_stat": f_stat,
        "p_f": p_f,
        "null_beta": fit_null.params[1],
        "null_r2": fit_null.rsquared,
        "seg1": {"alpha": alpha1, "beta": beta1, "r2": fit1.rsquared,
                 "p_beta": fit1.pvalues[1], "n": bp_idx},
        "seg2": {"alpha": alpha2, "beta": beta2, "r2": fit2.rsquared,
                 "p_beta": fit2.pvalues[1], "n": n - bp_idx},
        "all_wrss": all_wrss,
    }

    sig = "JA" if p_f < 0.05 else "NEIN"
    print(f"\n{'='*70}")
    print(f"  {label}  (Nested: nur 2020Q2–2026Q1)")
    print(f"{'='*70}")
    print(f"  Nullmodell (1 Gerade): β = {fit_null.params[1]:.6f}, "
          f"R² = {fit_null.rsquared:.4f}, WRSS = {wrss_null:.4f}")
    print(f"  Breakpoint bei: {quartale[bp_idx]}  (Quartal {t[bp_idx]})")
    print(f"  Segment A ({quartale[0]} – {quartale[bp_idx - 1]}): "
          f"β = {beta1:.6f}, R² = {fit1.rsquared:.4f}")
    print(f"  Segment B ({quartale[bp_idx]} – {quartale[-1]}): "
          f"β = {beta2:.6f}, R² = {fit2.rsquared:.4f}")
    print(f"  WRSS (piecewise) = {wrss_pw:.4f}")
    print(f"  F-Statistik = {f_stat:.3f}, p = {p_f:.4f}")
    print(f"  Signifikant besser als Nullmodell (α=0.05)? → {sig}")

# ── Kombinierter Plot (3 Subplots) ────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

for ax, (col, label, c1, c2, ylabel) in zip(axes, SCORES):
    y = df_seg[col].values
    r = results[col]
    bp = r["bp_idx"]

    mask1 = np.arange(n) < bp
    mask2 = ~mask1

    # Datenpunkte
    ax.scatter(t[mask1], y[mask1],
               s=weights[mask1] / weights.max() * 120,
               alpha=0.5, color=c1,
               label=f"Seg. A ({quartale[0]}–{quartale[bp - 1]})")
    ax.scatter(t[mask2], y[mask2],
               s=weights[mask2] / weights.max() * 120,
               alpha=0.5, color=c2,
               label=f"Seg. B ({quartale[bp]}–{quartale[-1]})")

    # Trendlinien
    t1, t2 = t[mask1], t[mask2]
    s1, s2 = r["seg1"], r["seg2"]

    ax.plot(t1, s1["alpha"] + s1["beta"] * t1,
            lw=2, ls="--", color=c1,
            label=f"Trend A: β={s1['beta']:.6f}")
    ax.plot(t2, s2["alpha"] + s2["beta"] * t2,
            lw=2, ls="--", color=c2,
            label=f"Trend B: β={s2['beta']:.6f}")

    # Nullmodell (gestrichelt grau)
    trend_null = fit_null.params[0] + r["null_beta"] * t
    ax.plot(t, results[col]["null_beta"] * t +
            wls_single(t, y, weights).params[0],
            lw=1.5, ls="-.", color="gray", alpha=0.5,
            label=f"Nullmodell: β={r['null_beta']:.6f}")

    # Vertikale Linie am Breakpoint
    ax.axvline(x=t[bp] - 0.5, color="gray", ls=":", lw=1.5,
               label=f"Breakpoint: {r['bp_quartal']}")

    # ChatGPT-Linie zum Vergleich (2023Q1 = t=21)
    ax.axvline(x=20.5, color="orange", ls=":", lw=1.2, alpha=0.7,
               label="ChatGPT-Release")

    # F-Test Annotation
    sig_label = f"F={r['f_stat']:.2f}, p={r['p_f']:.3f}"
    sig_label += " (sig.)" if r["p_f"] < 0.05 else " (n.s.)"
    ax.annotate(sig_label, xy=(0.98, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))

    ax.set_ylabel(ylabel)
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(fontsize=6.5, ncol=3, loc="upper left")

# X-Achse nur unten
axes[-1].set_xticks(t)
axes[-1].set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
axes[-1].set_xlabel("Quartal")

fig.suptitle("Nested Piecewise WLS – Sekundärer Breakpoint im abgeflachten Segment (ab 2020Q2)",
             fontsize=11, fontweight="bold")
fig.tight_layout()

out_combined = OUT_DIR / "combined_nested_piecewise.png"
fig.savefig(out_combined, dpi=200)
plt.close(fig)
print(f"\nSaved {out_combined.name}")

# ── Einzel-Plots ──────────────────────────────────────────────────────
for col, label, c1, c2, ylabel in SCORES:
    y = df_seg[col].values
    r = results[col]
    bp = r["bp_idx"]

    mask1 = np.arange(n) < bp
    mask2 = ~mask1

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.scatter(t[mask1], y[mask1],
               s=weights[mask1] / weights.max() * 120,
               alpha=0.5, color=c1,
               label=f"Seg. A ({quartale[0]}–{quartale[bp - 1]})")
    ax.scatter(t[mask2], y[mask2],
               s=weights[mask2] / weights.max() * 120,
               alpha=0.5, color=c2,
               label=f"Seg. B ({quartale[bp]}–{quartale[-1]})")

    t1, t2 = t[mask1], t[mask2]
    s1, s2 = r["seg1"], r["seg2"]

    ax.plot(t1, s1["alpha"] + s1["beta"] * t1,
            lw=2, ls="--", color=c1,
            label=f"Trend A: β={s1['beta']:.6f}")
    ax.plot(t2, s2["alpha"] + s2["beta"] * t2,
            lw=2, ls="--", color=c2,
            label=f"Trend B: β={s2['beta']:.6f}")

    ax.axvline(x=t[bp] - 0.5, color="gray", ls=":", lw=1.5,
               label=f"Breakpoint: {r['bp_quartal']}")
    ax.axvline(x=20.5, color="orange", ls=":", lw=1.2, alpha=0.7,
               label="ChatGPT-Release")

    sig_label = f"F={r['f_stat']:.2f}, p={r['p_f']:.3f}"
    sig_label += " (sig.)" if r["p_f"] < 0.05 else " (n.s.)"
    ax.annotate(sig_label, xy=(0.98, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))

    ax.set_xlabel("Quartal")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Nested Piecewise WLS – {label} (ab 2020Q2)")
    ax.set_xticks(t)
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = OUT_DIR / f"nested_piecewise_{col}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.name}")

# ── Zusammenfassung als CSV ───────────────────────────────────────────
rows = []
for col, label, *_ in SCORES:
    r = results[col]
    rows.append({
        "score": col,
        "segment": f"{quartale[0]}–{quartale[-1]}",
        "breakpoint_quartal": r["bp_quartal"],
        "breakpoint_t": r["bp_t"],
        "null_beta": r["null_beta"],
        "null_r2": r["null_r2"],
        "null_wrss": r["wrss_null"],
        "seg_a_beta": r["seg1"]["beta"],
        "seg_a_r2": r["seg1"]["r2"],
        "seg_a_p_beta": r["seg1"]["p_beta"],
        "seg_a_n": r["seg1"]["n"],
        "seg_b_beta": r["seg2"]["beta"],
        "seg_b_r2": r["seg2"]["r2"],
        "seg_b_p_beta": r["seg2"]["p_beta"],
        "seg_b_n": r["seg2"]["n"],
        "pw_wrss": r["wrss_pw"],
        "f_stat": r["f_stat"],
        "p_f": r["p_f"],
        "significant_0.05": r["p_f"] < 0.05,
    })

summary = pd.DataFrame(rows)
summary_path = OUT_DIR / "nested_piecewise_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"\nSaved {summary_path.name}")
