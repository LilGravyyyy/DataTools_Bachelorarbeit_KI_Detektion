"""
Zählt Vorkommen von 'corona' (case-insensitive) in Bundestagsreden pro Quartal.

Eingabe:  ../../stage3_speeches_master/*.ndjson
Ausgabe:  corona_quarterly.csv  (eine Zeile pro Quartal)
"""

import json
import re
from pathlib import Path

import pandas as pd

# ── Pfade ──────────────────────────────────────────────────────────────
INPUT_DIR = Path(__file__).resolve().parent.parent.parent / "stage3_speeches_master"
OUTPUT_PATH = Path(__file__).parent / "corona_quarterly.csv"

# ── Suchbegriff ───────────────────────────────────────────────────────
PATTERN = re.compile(r"corona", re.IGNORECASE)


def load_speeches(input_dir: Path) -> pd.DataFrame:
    """Liest alle NDJSON-Dateien ein und gibt ein DataFrame zurück."""
    records = []
    for f in sorted(input_dir.glob("*.ndjson")):
        print(f"  Lese {f.name} ...")
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                records.append({
                    "datum": rec["datum"],
                    "text_clean": rec.get("text_clean", ""),
                    "word_count": rec.get("word_count", 0),
                })
    df = pd.DataFrame(records)
    df["datum"] = pd.to_datetime(df["datum"])
    return df


def add_quarter_column(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt eine Spalte 'quartal' im Format 'YYYYQX' hinzu."""
    df["quartal"] = df["datum"].dt.to_period("Q").astype(str)
    return df


def count_corona(df: pd.DataFrame) -> pd.DataFrame:
    """Zählt Corona-Vorkommen pro Rede."""
    df["corona_count"] = df["text_clean"].apply(lambda t: len(PATTERN.findall(t)))
    df["corona_mentioned"] = (df["corona_count"] > 0).astype(int)
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregiert Corona-Häufigkeit pro Quartal."""
    grouped = df.groupby("quartal")

    result = pd.DataFrame({
        "quartal": grouped["quartal"].first(),
        "n_speeches": grouped.size(),
        "corona_total": grouped["corona_count"].sum(),
        "corona_mean_per_speech": grouped["corona_count"].mean(),
        "corona_median_per_speech": grouped["corona_count"].median(),
        "corona_std_per_speech": grouped["corona_count"].std(),
        "corona_max_per_speech": grouped["corona_count"].max(),
        "speeches_with_corona": grouped["corona_mentioned"].sum(),
        "share_speeches_with_corona": grouped["corona_mentioned"].mean(),
    }).reset_index(drop=True)

    result = result.sort_values("quartal").reset_index(drop=True)
    return result


def main():
    print(f"Lade Reden aus {INPUT_DIR} ...")
    df = load_speeches(INPUT_DIR)
    print(f"  {len(df):,} Reden geladen.")

    df = add_quarter_column(df)
    df = count_corona(df)

    print("Aggregiere Corona-Häufigkeit nach Quartalen ...")
    result = aggregate(df)
    print(f"  {len(result)} Quartale gefunden.")

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Ergebnis gespeichert: {OUTPUT_PATH}")

    # Vorschau
    print("\n── Vorschau ──")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
