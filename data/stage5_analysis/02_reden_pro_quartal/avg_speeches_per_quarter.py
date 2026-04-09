"""
Durchschnittliche Anzahl der Reden pro Quartal.

Erzeugt zwei CSVs:
  1. avg_speeches_per_quarter.csv          – Gesamtdurchschnitt (alle Quartale)
  2. avg_speeches_before_after_gpt.csv     – getrennt vor/nach ChatGPT (Cutoff: 2023Q1)
"""

import pandas as pd
from pathlib import Path

# ── Pfade ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
QUARTERLY_CSV = (
    BASE_DIR.parents[0]
    / "03_quartalsaggregation"
    / "scores_quarterly.csv"
)
OUT_DIR = BASE_DIR

# ── Daten laden ───────────────────────────────────────────────────────
df = pd.read_csv(QUARTERLY_CSV)
n_speeches = df["n_speeches"]

# ── 1) Gesamtdurchschnitt ────────────────────────────────────────────
summary_total = pd.DataFrame([{
    "n_quarters": len(n_speeches),
    "total_speeches": int(n_speeches.sum()),
    "mean_speeches_per_quarter": round(n_speeches.mean(), 1),
    "median_speeches_per_quarter": round(n_speeches.median(), 1),
    "min_speeches": int(n_speeches.min()),
    "max_speeches": int(n_speeches.max()),
    "std_speeches": round(n_speeches.std(), 1),
}])

out_total = OUT_DIR / "avg_speeches_per_quarter.csv"
summary_total.to_csv(out_total, index=False)
print(f"Saved {out_total.name}")
print(summary_total.to_string(index=False))

# ── 2) Vor / Nach ChatGPT ────────────────────────────────────────────
CUTOFF_IDX = 20  # 2018Q1–2022Q4 = Index 0–19, 2023Q1– = Index 20+

periods = {
    "before_chatgpt": n_speeches.iloc[:CUTOFF_IDX],
    "after_chatgpt":  n_speeches.iloc[CUTOFF_IDX:],
}

rows = []
for period, series in periods.items():
    rows.append({
        "period": period,
        "n_quarters": len(series),
        "total_speeches": int(series.sum()),
        "mean_speeches_per_quarter": round(series.mean(), 1),
        "median_speeches_per_quarter": round(series.median(), 1),
        "min_speeches": int(series.min()),
        "max_speeches": int(series.max()),
        "std_speeches": round(series.std(), 1),
    })

summary_split = pd.DataFrame(rows)

out_split = OUT_DIR / "avg_speeches_before_after_gpt.csv"
summary_split.to_csv(out_split, index=False)
print(f"\nSaved {out_split.name}")
print(summary_split.to_string(index=False))
