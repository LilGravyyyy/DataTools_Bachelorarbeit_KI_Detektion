"""
Analysiert die Chunk-Anzahl-Verteilung pro Methode aus detector_scores.ndjson.
Gibt aus, wie viele Reden <2, ==2, ==3, >3 Chunks haben.
"""

import json
import csv
from pathlib import Path
from collections import Counter

NDJSON_PATH = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUT_DIR = Path(__file__).resolve().parent

# Chunk-Felder und ihre Methodennamen
CHUNK_FIELDS = {
    "chunk_count": "GLTR / PPL (GPT-2, 512)",
    "bino_chunk_count": "Binoculars (Qwen, 512)",
}


def load_chunk_counts(path):
    counts = {field: [] for field in CHUNK_FIELDS}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for field in CHUNK_FIELDS:
                val = rec.get(field)
                if val is not None:
                    counts[field].append(int(val))
    return counts


def build_distribution(values):
    counter = Counter(values)
    total = len(values)
    buckets = {
        "1_chunk": 0,
        "2_chunks": 0,
        "3_chunks": 0,
        "4plus_chunks": 0,
    }
    for k, v in counter.items():
        if k == 1:
            buckets["1_chunk"] += v
        elif k == 2:
            buckets["2_chunks"] += v
        elif k == 3:
            buckets["3_chunks"] += v
        elif k >= 4:
            buckets["4plus_chunks"] += v

    return buckets, total, counter


def main():
    counts = load_chunk_counts(NDJSON_PATH)

    rows = []
    for field, method_name in CHUNK_FIELDS.items():
        values = counts[field]
        buckets, total, counter = build_distribution(values)

        row = {
            "Methode": method_name,
            "Gesamt": total,
            "1_Chunk": buckets["1_chunk"],
            "1_Chunk_pct": round(100 * buckets["1_chunk"] / total, 1),
            "2_Chunks": buckets["2_chunks"],
            "2_Chunks_pct": round(100 * buckets["2_chunks"] / total, 1),
            "3_Chunks": buckets["3_chunks"],
            "3_Chunks_pct": round(100 * buckets["3_chunks"] / total, 1),
            "4plus_Chunks": buckets["4plus_chunks"],
            "4plus_Chunks_pct": round(100 * buckets["4plus_chunks"] / total, 1),
        }
        rows.append(row)

        # Detaillierte Verteilung auf Konsole
        print(f"\n=== {method_name} ({total} Reden) ===")
        for k in sorted(counter.keys()):
            pct = 100 * counter[k] / total
            print(f"  {k} Chunks: {counter[k]:>6} Reden ({pct:5.1f}%)")
        print(f"  ---")
        print(f"  < 2 Chunks: {buckets['1_chunk']:>6} ({100*buckets['1_chunk']/total:5.1f}%)")
        print(f"  >= 2 Chunks: {total - buckets['1_chunk']:>6} ({100*(total - buckets['1_chunk'])/total:5.1f}%)")
        print(f"  > 3 Chunks: {buckets['4plus_chunks']:>6} ({100*buckets['4plus_chunks']/total:5.1f}%)")

    # CSV speichern
    out_path = OUT_DIR / "chunk_count_distribution.csv"
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV gespeichert: {out_path}")


if __name__ == "__main__":
    main()
