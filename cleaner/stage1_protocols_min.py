"""
Stage 1: Rohprotokolle auf minimale Felder reduzieren.

Liest die rohen NDJSON-Dateien aus data/stage0_raw/ und extrahiert nur die
fuer die weitere Verarbeitung relevanten Felder: protokoll_id,
dokumentnummer, datum und text. Records mit fehlenden Pflichtfeldern
werden verworfen.

Aufruf:
    python cleaner/stage1_protocols_min.py [--input DIR] [--outdir DIR]
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

from helper.io import read_jsonl, write_jsonl, write_json
from helper import paths

REQUIRED_FIELDS = ("id", "dokumentnummer", "datum", "text")


def extract_protocol_min(rec: dict) -> dict | None:
    """Extrahiert die Pflichtfelder aus einem Roh-Record. Gibt None bei fehlenden Feldern zurueck."""
    for field in REQUIRED_FIELDS:
        if not rec.get(field):
            return None

    return {
        "protokoll_id": str(rec["id"]),
        "dokumentnummer": str(rec["dokumentnummer"]),
        "datum": str(rec["datum"]),
        "text": str(rec["text"]),
    }


def process_one_file(input_file: Path, out_data: Path, extra_dir: Path, limit: Optional[int] = None,) -> None:
    """Verarbeitet eine einzelne NDJSON-Datei und schreibt die minimierten Records."""
    out_data.parent.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    out_stats = extra_dir / f"{input_file.stem}.stats.json"
    out_manifest = extra_dir / f"{input_file.stem}.manifest.json"

    records_in = 0
    records_out = 0
    dropped = 0

    def generator():
        nonlocal records_in, records_out, dropped
        for rec in read_jsonl(input_file):
            records_in += 1
            reduced = extract_protocol_min(rec)
            if reduced is None:
                dropped += 1
                continue
            records_out += 1
            yield reduced

            if limit is not None and records_out >= limit:
                break

    write_jsonl(generator(), out_data)

    stats_obj = {
        "records_in": records_in,
        "records_out": records_out,
        "records_dropped_missing_fields": dropped,
    }
    write_json(stats_obj, out_stats)

    manifest_obj = {
        "stage": "stage1_protocols_min",
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": str(input_file.resolve()),
        "output": str(out_data.resolve()),
        "parameters": {
            "limit": limit,
            "fields": ["id->protokoll_id", "dokumentnummer", "datum", "text"],
        },
        "stats": stats_obj,
    }
    write_json(manifest_obj, out_manifest)

    print(f"[OK] {input_file.name} -> {out_data} (out={records_out}, dropped={dropped})")


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Rohprotokolle auf minimale Felder reduzieren.")
    parser.add_argument(
        "--input",
        default=str(paths.STAGE0_DIR),
        help="Eingabedatei oder -verzeichnis (Standard: STAGE0_DIR).",
    )
    parser.add_argument(
        "--outdir",
        default=str(paths.STAGE1_DIR),
        help="Ausgabeverzeichnis (Standard: STAGE1_DIR).",
    )
    parser.add_argument(
        "--pattern",
        default="*.ndjson",
        help="Glob-Muster bei Verzeichnis-Input (Standard: *.ndjson).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional: Maximale Anzahl Records pro Datei (zum Debuggen).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional: Expliziter Ausgabepfad (nur bei Einzeldatei-Input).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)

    # Fall 1: Input ist ein Verzeichnis -> Batch-Verarbeitung
    if input_path.is_dir():
        if args.output is not None:
            raise ValueError("--output ist nur bei Einzeldateien erlaubt, nicht bei Verzeichnissen.")

        files = sorted(input_path.glob(args.pattern))
        if not files:
            print(f"[WARN] Keine Dateien gefunden fuer {args.pattern} in {input_path}")
            return

        extra_dir = outdir / "extra"
        for f in files:
            out_data = outdir / f.name
            process_one_file(f, out_data=out_data, extra_dir=extra_dir, limit=args.limit)

        print(f"[DONE] {len(files)} Dateien verarbeitet")
        return

    # Fall 2: Input ist eine einzelne Datei
    if not input_path.is_file():
        raise FileNotFoundError(f"Eingabedatei nicht gefunden: {input_path}")

    # Standard-Ausgabepfad fuer Einzeldatei
    if args.output is None:
        out_data = outdir / input_path.name
        extra_dir = outdir / "extra"
        process_one_file(input_path, out_data=out_data, extra_dir=extra_dir, limit=args.limit)
        return

    # Expliziter Ausgabepfad (zum Debuggen)
    out_file = Path(args.output)
    # Artefakte (Stats, Manifest) werden im Unterordner "extra" abgelegt
    extra_dir = out_file.parent / "extra"
    process_one_file(input_path, out_data=out_file, extra_dir=extra_dir, limit=args.limit)

if __name__ == "__main__":
    main()
