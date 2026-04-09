"""
Berechnet durchschnittliche Chunk-Statistiken aus detector_scores.ndjson.

Filtert Reden auf 80-5000 Woerter und berechnet fuer GLTR/PPL und Binoculars:
  - Durchschnittliche Tokenzahl pro Rede
  - Durchschnittliche Chunk-Anzahl (512er und 1024er Fenster)
  - Durchschnittliche Chunk-Laenge in Tokens (512er und 1024er Fenster)

Fuer 512 werden die tatsaechlichen Werte aus der Pipeline verwendet.
Fuer 1024 wird die Chunk-Anzahl aus der Tokenzahl simuliert
(gleiche Logik wie helper/chunking.py: Sliding Window, Overlap=50, min_tokens=50).
"""

from __future__ import annotations

import json
import csv
from pathlib import Path

# --- Pfade ---
SCORES_PATH = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "real_chunk_stats.csv"

# --- Chunking-Parameter (identisch zu Pipeline) ---
OVERLAP = 50
MIN_TOKENS = 50

# --- Filter ---
MIN_WORDS = 379.5
MAX_WORDS = 7590


def simulate_chunk_count(total_tokens: int, chunk_size: int) -> int:
    """Simuliert make_chunks() aus helper/chunking.py und gibt Chunk-Anzahl zurueck."""
    if total_tokens < MIN_TOKENS:
        return 0
    step = max(1, chunk_size - OVERLAP)
    count = 0
    for start in range(0, total_tokens, step):
        chunk_len = min(chunk_size, total_tokens - start)
        if chunk_len >= MIN_TOKENS:
            count += 1
    return count


def simulate_avg_chunk_length(total_tokens: int, chunk_size: int) -> float:
    """Berechnet die durchschnittliche Chunk-Laenge in Tokens."""
    if total_tokens < MIN_TOKENS:
        return 0.0
    step = max(1, chunk_size - OVERLAP)
    lengths = []
    for start in range(0, total_tokens, step):
        chunk_len = min(chunk_size, total_tokens - start)
        if chunk_len >= MIN_TOKENS:
            lengths.append(chunk_len)
    return sum(lengths) / len(lengths) if lengths else 0.0


def main() -> None:
    print(f"Lade Daten aus: {SCORES_PATH}")

    # --- Daten einlesen und filtern ---
    speeches = []
    with open(SCORES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            wc = rec.get("word_count", 0)
            if MIN_WORDS <= wc <= MAX_WORDS:
                speeches.append(rec)

    n = len(speeches)
    print(f"Reden mit {MIN_WORDS}-{MAX_WORDS} Woertern: {n:,}")

    if n == 0:
        print("Keine Daten gefunden.")
        return

    # --- GLTR/PPL Statistiken (GPT-2 Tokenizer) ---
    gltr_tokens = [s["token_count"] for s in speeches]
    gltr_chunks_512 = [s["chunk_count"] for s in speeches]
    gltr_chunks_1024 = [simulate_chunk_count(t, 1024) for t in gltr_tokens]

    gltr_avg_chunk_len_512 = [
        simulate_avg_chunk_length(t, 512) for t in gltr_tokens
    ]
    gltr_avg_chunk_len_1024 = [
        simulate_avg_chunk_length(t, 1024) for t in gltr_tokens
    ]

    # --- Binoculars Statistiken (Qwen Tokenizer) ---
    bino_tokens = [s["bino_token_count"] for s in speeches]
    bino_chunks_512 = [s["bino_chunk_count"] for s in speeches]
    bino_chunks_1024 = [simulate_chunk_count(t, 1024) for t in bino_tokens]

    bino_avg_chunk_len_512 = [
        simulate_avg_chunk_length(t, 512) for t in bino_tokens
    ]
    bino_avg_chunk_len_1024 = [
        simulate_avg_chunk_length(t, 1024) for t in bino_tokens
    ]

    # --- Ergebnisse zusammenstellen ---
    results = [
        {
            "Methode": "GLTR / PPL (GPT-2)",
            "Fenstergroesse": 512,
            "Anzahl_Reden": n,
            "Mittlere_Tokenzahl_pro_Rede": round(sum(gltr_tokens) / n, 1),
            "Mittlere_Chunk_Anzahl": round(sum(gltr_chunks_512) / n, 3),
            "Mittlere_Chunk_Laenge_Tokens": round(
                sum(gltr_avg_chunk_len_512) / n, 1
            ),
        },
        {
            "Methode": "GLTR / PPL (GPT-2)",
            "Fenstergroesse": 1024,
            "Anzahl_Reden": n,
            "Mittlere_Tokenzahl_pro_Rede": round(sum(gltr_tokens) / n, 1),
            "Mittlere_Chunk_Anzahl": round(sum(gltr_chunks_1024) / n, 3),
            "Mittlere_Chunk_Laenge_Tokens": round(
                sum(gltr_avg_chunk_len_1024) / n, 1
            ),
        },
        {
            "Methode": "Binoculars (Qwen)",
            "Fenstergroesse": 512,
            "Anzahl_Reden": n,
            "Mittlere_Tokenzahl_pro_Rede": round(sum(bino_tokens) / n, 1),
            "Mittlere_Chunk_Anzahl": round(sum(bino_chunks_512) / n, 3),
            "Mittlere_Chunk_Laenge_Tokens": round(
                sum(bino_avg_chunk_len_512) / n, 1
            ),
        },
        {
            "Methode": "Binoculars (Qwen)",
            "Fenstergroesse": 1024,
            "Anzahl_Reden": n,
            "Mittlere_Tokenzahl_pro_Rede": round(sum(bino_tokens) / n, 1),
            "Mittlere_Chunk_Anzahl": round(sum(bino_chunks_1024) / n, 3),
            "Mittlere_Chunk_Laenge_Tokens": round(
                sum(bino_avg_chunk_len_1024) / n, 1
            ),
        },
    ]

    # --- Konsolenausgabe ---
    print(f"\n{'='*80}")
    print(f"Chunk-Statistiken fuer Reden mit {MIN_WORDS}-{MAX_WORDS} Woertern")
    print(f"{'='*80}\n")

    for r in results:
        print(f"  {r['Methode']}  |  Fenster: {r['Fenstergroesse']}")
        print(f"    Mittlere Tokenzahl/Rede:   {r['Mittlere_Tokenzahl_pro_Rede']}")
        print(f"    Mittlere Chunk-Anzahl:     {r['Mittlere_Chunk_Anzahl']}")
        print(f"    Mittlere Chunk-Laenge:     {r['Mittlere_Chunk_Laenge_Tokens']} Tokens")
        print()

    # --- CSV schreiben ---
    fieldnames = list(results[0].keys())
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"CSV gespeichert: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
