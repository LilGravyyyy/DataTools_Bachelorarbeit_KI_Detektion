"""
Feingranulare Wortanzahl-Verteilung fuer Reden ab 5000 Woertern.
Zeigt, wo grosse Luecken/Spruenge in der Verteilung liegen.
Speichert das Ergebnis als CSV.
"""

import json
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2]
NDJSON_PATH = DATA_DIR / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_CSV = Path(__file__).resolve().parent / "word_count_verteilung_ab_5000.csv"

THRESHOLD = 5000

BINS = [
    (5000, 5500),
    (5501, 6000),
    (6001, 6500),
    (6501, 7000),
    (7001, 7500),
    (7501, 8000),
    (8001, 9000),
    (9001, 10000),
    (10001, 12500),
    (12501, 15000),
    (15001, 20000),
    (20001, 30000),
    (30001, 50000),
    (50001, None),   # offen nach oben
]


def main():
    word_counts = []
    with open(NDJSON_PATH, encoding="utf-8") as f:
        for line in f:
            wc = json.loads(line)["word_count"]
            if wc >= THRESHOLD:
                word_counts.append(wc)

    n = len(word_counts)
    print(f"Reden mit >= {THRESHOLD} Woertern: {n:,}\n")

    rows = []
    for lo, hi in BINS:
        if hi is None:
            count = sum(1 for w in word_counts if w >= lo)
            label = f"{lo}+"
        else:
            count = sum(1 for w in word_counts if lo <= w <= hi)
            label = f"{lo} – {hi}"

        pct = round(count / n * 100, 1) if n else 0
        rows.append({"Bereich": label, "Anzahl": count, "Anteil (%)": pct})
        print(f"  {label:>14}  |  {count:>4}  |  {pct:>5.1f}%")

    check = sum(r["Anzahl"] for r in rows)
    print(f"\nSumme: {check}  (erwartet: {n})")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Bereich", "Anzahl", "Anteil (%)"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV gespeichert: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
