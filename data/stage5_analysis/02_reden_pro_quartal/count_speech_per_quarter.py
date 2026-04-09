"""
Zählt die Anzahl der Reden pro Quartal (nach Wortanzahl-Filter)
und erzeugt ein Balkendiagramm sowie eine CSV-Datei.

Eingabe:  ../../../stage4_detector_scores/detector_scores.ndjson
Ausgabe:  count_speech_per_quarter.csv
          count_speech_per_quarter.png
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ── Pfade ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR.parent.parent.parent / "stage4_detector_scores" / "detector_scores.ndjson"
CSV_PATH = BASE_DIR / "count_speech_per_quarter.csv"
PNG_PATH = BASE_DIR / "count_speech_per_quarter.png"

# ── Wortanzahl-Filter ────────────────────────────────────────────────
MIN_WORDS = 380
MAX_WORDS = 7590


def main():
    # Daten laden
    print(f"Lade Daten aus {INPUT_PATH} ...")
    records = []
    with open(INPUT_PATH, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    df["datum"] = pd.to_datetime(df["datum"])
    print(f"  {len(df):,} Reden geladen.")

    # Wortanzahl-Filter
    before = len(df)
    df = df[(df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)]
    print(f"  Filter {MIN_WORDS}–{MAX_WORDS} Wörter: {before:,} → {len(df):,} Reden")

    # Quartalsspalte
    df["quartal"] = df["datum"].dt.to_period("Q").astype(str)

    # Gruppieren & Zählen
    counts = df.groupby("quartal").size().reset_index(name="n_speeches")
    counts = counts.sort_values("quartal").reset_index(drop=True)
    print(f"  {len(counts)} Quartale gefunden.")

    # CSV speichern
    counts.to_csv(CSV_PATH, index=False)
    print(f"CSV gespeichert: {CSV_PATH}")

    # Balkendiagramm
    quartale = counts["quartal"]
    x = range(len(quartale))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, counts["n_speeches"], color="#2563eb", label="Anzahl Reden")

    ax.set_xlabel("Quartal")
    ax.set_ylabel("Anzahl Reden")
    ax.set_title("Anzahl der Reden pro Quartal")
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
