"""
Berechnet deskriptive Statistiken und Häufigkeitsverteilung
nach Wortanzahl (word_count) aus detector_scores.ndjson.
"""

import json
import statistics
import csv
from pathlib import Path

NDJSON_PATH = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_PATH = Path(__file__).resolve().parent / "deskriptive_statistiken.csv"

# Empirische Wortanzahl-Grenzen (aus Lesegeschwindigkeit: 3–60 Min × 126,5 Wörter/Min)
MIN_WORDS = 380
MAX_WORDS = 7_590

# Bins: (Untergrenze, Obergrenze exklusiv, Label)
WORD_COUNT_BINS = [
    (1, 101, "1 -- 100"),
    (101, 251, "101 -- 250"),
    (251, 501, "251 -- 500"),
    (501, 1001, "501 -- 1.000"),
    (1001, 2001, "1.001 -- 2.000"),
    (2001, 5001, "2.001 -- 5.000"),
    (5001, 10001, "5.001 -- 10.000"),
    (10001, None, "10.001+"),
]


def main():
    word_counts = []

    with open(NDJSON_PATH, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            word_counts.append(record["word_count"])

    n_total = len(word_counts)
    print(f"Gelesene Reden (gesamt): {n_total:,}")

    word_counts = [w for w in word_counts if MIN_WORDS <= w <= MAX_WORDS]
    n = len(word_counts)
    print(f"Nach Filter ({MIN_WORDS:,}–{MAX_WORDS:,} Wörter): {n:,} "
          f"({n_total - n:,} entfernt)\n")

    # Gesamtstatistiken
    print(f"  Min={min(word_counts):>7,} | Max={max(word_counts):>7,} "
          f"| Mean={statistics.mean(word_counts):>10,.2f} "
          f"| Median={statistics.median(word_counts):>10,.2f}\n")

    # Häufigkeitsverteilung
    rows = []
    for lo, hi, label in WORD_COUNT_BINS:
        if hi is None:
            count = sum(1 for w in word_counts if w >= lo)
        else:
            count = sum(1 for w in word_counts if lo <= w < hi)
        pct = 100 * count / n
        row = {
            "Bin": label,
            "Anzahl": count,
            "Anteil (%)": round(pct, 1),
        }
        rows.append(row)
        print(f"  {label:<26} | {count:>6,} Reden | {pct:>5.1f} %")

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV gespeichert: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
