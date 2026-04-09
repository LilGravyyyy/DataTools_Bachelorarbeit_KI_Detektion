"""
Aggregiert alle Detektor-Scores aus detector_scores.ndjson nach Quartalen.

Eingabe:  ../../stage4_detector_scores/detector_scores.ndjson
Ausgabe:  scores_quarterly.csv  (eine Zeile pro Quartal mit Statistiken)
"""

import json
from pathlib import Path

import pandas as pd

# ── Pfade ──────────────────────────────────────────────────────────────
INPUT_PATH = Path(__file__).resolve().parent.parent.parent / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_PATH = Path(__file__).parent / "scores_quarterly.csv"

# ── Wortanzahl-Filter ─────────────────────────────────────────────────
MIN_WORDS = 379.5
MAX_WORDS = 7590

# ── Score-Spalten, die aggregiert werden sollen ────────────────────────
SCORE_COLS = [
    "ppl_median",
    "gltr_top10_frac",
    "gltr_top100_frac",
    "gltr_top1000_frac",
    "gltr_rest_frac",
    "bino_score",
    "roberta_score",
    "id_score",
]

# ── Aggregationsfunktionen ─────────────────────────────────────────────
AGG_FUNCS = ["mean", "median", "std", "min", "max"]


def load_data(path: Path) -> pd.DataFrame:
    """Liest NDJSON ein und gibt ein DataFrame zurück."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    df["datum"] = pd.to_datetime(df["datum"])
    return df


def add_quarter_column(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt eine Spalte 'quartal' im Format 'YYYY-QX' hinzu."""
    df["quartal"] = df["datum"].dt.to_period("Q").astype(str)
    return df


def aggregate_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregiert Score-Spalten pro Quartal."""
    grouped = df.groupby("quartal")

    # Anzahl Reden pro Quartal
    count = grouped.size().rename("n_speeches")

    # Aggregation pro Score
    agg_dict = {col: AGG_FUNCS for col in SCORE_COLS}
    stats = grouped[SCORE_COLS].agg(agg_dict)

    # Spalten-MultiIndex auflösen → z.B. "ppl_median_mean"
    stats.columns = ["_".join(col) for col in stats.columns]

    result = pd.concat([count, stats], axis=1).reset_index()
    result = result.sort_values("quartal").reset_index(drop=True)
    return result


def main():
    print(f"Lade Daten aus {INPUT_PATH} ...")
    df = load_data(INPUT_PATH)
    print(f"  {len(df):,} Reden geladen.")

    df = add_quarter_column(df)

    before = len(df)
    df = df[(df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)]
    print(f"  Filter {MIN_WORDS}–{MAX_WORDS} Wörter: {before:,} → {len(df):,} Reden")

    print("Aggregiere Scores nach Quartalen ...")
    result = aggregate_scores(df)
    print(f"  {len(result)} Quartale gefunden.")

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Ergebnis gespeichert: {OUTPUT_PATH}")

    # Vorschau
    print("\n── Vorschau (erste 5 Quartale) ──")
    preview_cols = ["quartal", "n_speeches"] + [
        f"{s}_mean" for s in SCORE_COLS
    ]
    print(result[preview_cols].head().to_string(index=False))


if __name__ == "__main__":
    main()
