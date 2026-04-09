"""
Berechnet die prozentuale Steigerung zwischen dem ersten Quartal (2018Q1)
und dem letzten Quartal (2026Q1) fuer PPL, Bino und GLTR.
"""

import pandas as pd
from pathlib import Path

csv_path = Path(__file__).parent / "scores_quarterly.csv"
df = pd.read_csv(csv_path)

first = df.iloc[0]
last = df.iloc[-1]

scores = {
    "PPL (ppl_median_median)": ("ppl_median_median", first["ppl_median_median"], last["ppl_median_median"]),
    "Bino (bino_score_median)": ("bino_score_median", first["bino_score_median"], last["bino_score_median"]),
    "GLTR (gltr_top10_frac_median)": ("gltr_top10_frac_median", first["gltr_top10_frac_median"], last["gltr_top10_frac_median"]),
}

print(f"Erstes Quartal:  {first['quartal']}")
print(f"Letztes Quartal: {last['quartal']}")
print("-" * 60)

rows = []
for label, (col, val_first, val_last) in scores.items():
    pct_change = ((val_last - val_first) / val_first) * 100
    print(f"\n{label}:")
    print(f"  {first['quartal']}: {val_first:.4f}")
    print(f"  {last['quartal']}:  {val_last:.4f}")
    print(f"  Steigerung:    {pct_change:+.2f} %")
    rows.append({
        "score": label,
        "quartal_first": first["quartal"],
        "value_first": round(val_first, 4),
        "quartal_last": last["quartal"],
        "value_last": round(val_last, 4),
        "pct_change": round(pct_change, 2),
    })

out_path = Path(__file__).parent / "percent_steigung_first_last.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f"\nCSV gespeichert: {out_path}")
