"""
Häufigkeitsverteilung der Wortanzahl über alle Reden.
Speichert das Ergebnis als CSV.
"""

import json
import csv
from pathlib import Path

NDJSON_PATH = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_PATH = Path(__file__).resolve().parent / "word_count_verteilung.csv"

# Empirische Wortanzahl-Grenzen (aus Lesegeschwindigkeit: 3–60 Min × 126,5 Wörter/Min)
MIN_WORDS = 380
MAX_WORDS = 7_590

BINS = [
    (MIN_WORDS, 500),
    (501, 1000),
    (1001, 2000),
    (2001, 5000),
    (5001, MAX_WORDS),
]


def main():
    word_counts = []
    with open(NDJSON_PATH, encoding="utf-8") as f:
        for line in f:
            word_counts.append(json.loads(line)["word_count"])

    n_total = len(word_counts)
    print(f"Gelesene Reden (gesamt): {n_total:,}")

    word_counts = [w for w in word_counts if MIN_WORDS <= w <= MAX_WORDS]
    n = len(word_counts)
    print(f"Nach Filter ({MIN_WORDS:,}–{MAX_WORDS:,} Wörter): {n:,} "
          f"({n_total - n:,} entfernt)\n")

    rows = []
    for lo, hi in BINS:
        count = sum(1 for w in word_counts if lo <= w <= hi)
        label = f"{lo} – {hi}"

        pct = round(count / n * 100, 1)
        rows.append({"Bereich": label, "Anzahl": count, "Anteil (%)": pct})
        print(f"  {label:>12}  |  {count:>6,}  |  {pct:>5.1f}%")

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Bereich", "Anzahl", "Anteil (%)"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV gespeichert: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
