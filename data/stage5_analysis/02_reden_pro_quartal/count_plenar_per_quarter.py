"""
Zählt die Anzahl der Plenarprotokolle pro Quartal aus den stage1-Rohdaten
und erzeugt ein Balkendiagramm sowie eine CSV-Datei.

Eingabe:  ../../stage1_protocols_min/*.ndjson
Ausgabe:  count_plenar_per_quarter.csv
          count_plenar_per_quarter.png
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ── Pfade ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR.parents[1] / "stage1_protocols_min"
CSV_PATH = BASE_DIR / "count_plenar_per_quarter.csv"
PNG_PATH = BASE_DIR / "count_plenar_per_quarter.png"


def main():
    # Daten laden (nur protokoll_id + datum, Text wird ignoriert)
    ndjson_files = sorted(INPUT_DIR.glob("*.ndjson"))
    print(f"Lade Daten aus {INPUT_DIR} ({len(ndjson_files)} Dateien) ...")

    records = []
    for fp in ndjson_files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                records.append({
                    "protokoll_id": obj["protokoll_id"],
                    "datum": obj["datum"],
                })
    df = pd.DataFrame(records)
    print(f"  {len(df):,} Protokolle geladen.")

    # Deduplizierung nach protokoll_id
    before = len(df)
    df = df.drop_duplicates(subset="protokoll_id")
    if len(df) < before:
        print(f"  Duplikate entfernt: {before:,} → {len(df):,}")

    # Quartalsspalte
    df["datum"] = pd.to_datetime(df["datum"])
    df["quartal"] = df["datum"].dt.to_period("Q").astype(str)

    # Gruppieren & Zählen
    counts = df.groupby("quartal").size().reset_index(name="n_protocols")
    counts = counts.sort_values("quartal").reset_index(drop=True)
    print(f"  {len(counts)} Quartale gefunden.")

    # CSV speichern
    counts.to_csv(CSV_PATH, index=False)
    print(f"CSV gespeichert: {CSV_PATH}")

    # Balkendiagramm
    quartale = counts["quartal"]
    x = range(len(quartale))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, counts["n_protocols"], color="#2563eb", label="Anzahl Protokolle")

    ax.set_xlabel("Quartal")
    ax.set_ylabel("Anzahl Protokolle")
    ax.set_title("Anzahl der Plenarprotokolle pro Quartal")
    ax.set_xticks(list(x))
    ax.set_xticklabels(quartale, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=200)
    plt.close(fig)
    print(f"Diagramm gespeichert: {PNG_PATH}")

    # Vorschau
    print("\n── Vorschau ──")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
