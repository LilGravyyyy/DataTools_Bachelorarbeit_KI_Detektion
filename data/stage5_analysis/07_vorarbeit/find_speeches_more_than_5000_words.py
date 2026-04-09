"""Findet alle Reden mit mehr als 5000 Wörtern.

CSV:    Übersicht (speech_id, word_count, speaker, datum) aus stage4.
NDJSON: Vollständige Einträge aus stage3 (mit Redetext) zum Inspizieren.
"""

import json
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2]
STAGE4_PATH = DATA_DIR / "stage4_detector_scores" / "detector_scores.ndjson"
STAGE3_DIR = DATA_DIR / "stage3_speeches_master"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "speeches_more_than_5000_words.csv"
OUTPUT_NDJSON = OUTPUT_DIR / "speeches_more_than_5000_words.ndjson"
THRESHOLD = 5000

# 1) IDs aus stage4 sammeln, die über dem Threshold liegen
target_ids = set()
csv_rows = []

with open(STAGE4_PATH, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        if record["word_count"] > THRESHOLD:
            target_ids.add(record["speech_id"])
            csv_rows.append({
                "speech_id": record["speech_id"],
                "word_count": record["word_count"],
                "speaker_name": record.get("speaker_name", ""),
                "datum": record.get("datum", ""),
            })

csv_rows.sort(key=lambda x: x["word_count"], reverse=True)

# 2) Vollständige Einträge aus stage3 anhand der IDs laden
stage3_records = {}
for ndjson_file in sorted(STAGE3_DIR.glob("*.ndjson")):
    with open(ndjson_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["speech_id"] in target_ids:
                stage3_records[record["speech_id"]] = record

# Sortiert nach word_count (Reihenfolge der csv_rows)
full_records = [stage3_records[row["speech_id"]] for row in csv_rows if row["speech_id"] in stage3_records]

# 3) Speichern
with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["speech_id", "word_count", "speaker_name", "datum"])
    writer.writeheader()
    writer.writerows(csv_rows)

with open(OUTPUT_NDJSON, "w", encoding="utf-8") as f:
    for record in full_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

missing = target_ids - set(stage3_records.keys())
print(f"{len(target_ids)} Reden mit mehr als {THRESHOLD} Wörtern gefunden.")
print(f"{len(full_records)} davon in stage3 gefunden und als NDJSON gespeichert.")
if missing:
    print(f"⚠ {len(missing)} IDs nicht in stage3 gefunden: {missing}")
print(f"CSV:    {OUTPUT_CSV}")
print(f"NDJSON: {OUTPUT_NDJSON}")
