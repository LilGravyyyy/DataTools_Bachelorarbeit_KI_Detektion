"""
Stage 2: Einzelreden aus minimierten Protokollen extrahieren.

Parst die Protokolltexte anhand von Sprecher-Headern (z.B.
"Max Mustermann (SPD):") und extrahiert daraus einzelne Reden
mit Sprecher-Info, Zeilennummern und Rede-Text.

Heuristiken:
- Header-Erkennung via Regex (Klammer-Header, Rollen-Header)
- Guardrail: Header wird nur akzeptiert wenn Rede-Text folgt
- Start-Index: Erster validierter Header = Beginn der Debatte

Aufruf:
    python cleaner/stage2_parse_speeches.py [--input DIR] [--outdir DIR]
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from helper.io import read_jsonl, write_jsonl, write_json
from helper import paths


ROLE_HINTS = (
    "Präsident", "Präsidentin", "Vizepräsident", "Vizepräsidentin",
    "Bundesminister", "Bundesministerin",
    "Parl. Staatssekretär", "Parlamentarischer Staatssekretär",
)

HEADER_MAX_LEN = 160

HEADER_WITH_PARENS_RE = re.compile(r"^.{2,160}\([^)]{2,60}\):\s*$")

HEADER_ROLE_RE = re.compile(r"^(Präsident(in)?|Vizepräsident(in)?)\s+.{2,120}:\s*$")

def normalize_text(text: str) -> str:
    """Normalisiert Zeilenumbrueche (Windows/Mac -> Unix)."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def is_header_line(line: str) -> bool:
    """Prueft ob eine Zeile ein Sprecher-Header ist (endet mit ':', enthaelt Rollen-/Klammer-Muster)."""
    s = line.strip()
    if not s:
        return False
    if len(s) > HEADER_MAX_LEN:
        return False
    if not s.endswith(":"):
        return False

    if HEADER_WITH_PARENS_RE.match(s):
        return True
    if HEADER_ROLE_RE.match(s):
        return True

    if any(h in s for h in ROLE_HINTS):
        return True

    return False


def looks_like_speech_text(lines: list[str], idx: int, window: int = 5) -> bool:
    """
    Guardrail: Ein Header ist nur gültig, wenn kurz danach echter Rede-Text folgt.
    Verhindert TOC-Namenslisten (Header/Header/Header ohne Text).
    """
    n = len(lines)
    for j in range(idx + 1, min(n, idx + 1 + window)):
        t = lines[j].strip()
        if not t:
            continue
        if is_header_line(t):
            return False
        if len(t) >= 30:
            return True
        if any(p in t for p in ("!", "?", ".", "…")):
            return True
        if len(t) >= 10 and any(p in t for p in (".", "!", "?")):
            return True
    return False


def find_start_index(lines: list[str]) -> tuple[int, bool]:
    """
    Findet den Start der inhaltlichen Debatte:
    erster Header, der durch Folge-Text validiert wird.
    """
    for i, line in enumerate(lines):
        if is_header_line(line) and looks_like_speech_text(lines, i):
            return i, True
    return 0, False


def iter_speeches_from_protocol(protocol: dict, limit_speeches: int | None = None) -> Iterator[dict]:
    """
    Generator: Iteriert ueber alle Reden eines Protokolls.

    Algorithmus:
    1. Text zeilenweise durchlaufen ab dem ersten validierten Header
    2. Bei jedem neuen Header: vorherige Rede flushen und neue beginnen
    3. Nicht-Header-Zeilen werden dem aktuellen Rede-Buffer angehaengt
    """
    protokoll_id = str(protocol["protokoll_id"])
    dokumentnummer = str(protocol["dokumentnummer"])
    datum = str(protocol["datum"])
    text = normalize_text(str(protocol["text"]))

    lines = text.split("\n")
    start_idx, start_found = find_start_index(lines)

    speech_idx = 0
    current_speaker: str | None = None
    buffer: list[str] = []
    line_start: int | None = None

    def flush(end_idx: int):
        nonlocal speech_idx, current_speaker, buffer, line_start
        if current_speaker is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return

        speech_idx += 1
        yield {
            "speech_id": f"{protokoll_id}_{speech_idx:05d}",
            "protokoll_id": protokoll_id,
            "dokumentnummer": dokumentnummer,
            "datum": datum,
            "speaker_raw": current_speaker.rstrip(":").strip(),
            "text_raw": body,
            "line_start": line_start if line_start is not None else 0,
            "line_end": end_idx,
            "start_marker_found": start_found,
        }

    for i in range(start_idx, len(lines)):
        line = lines[i]

        if is_header_line(line) and looks_like_speech_text(lines, i):
            if current_speaker is not None:
                yield from flush(i - 1)

            current_speaker = line.strip()
            buffer = []
            line_start = i + 1
            continue

        if current_speaker is None:
            continue

        buffer.append(line)

    if current_speaker is not None:
        yield from flush(len(lines) - 1)


def process_one_file(input_file: Path, out_data: Path, extra_dir: Path, limit: int | None = None) -> None:
    """Verarbeitet eine Stage-1-Datei und extrahiert alle Reden daraus."""
    out_data.parent.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    out_stats = extra_dir / f"{input_file.stem}.stats.json"
    out_manifest = extra_dir / f"{input_file.stem}.manifest.json"

    protocols_in = 0
    speeches_out = 0
    protocols_start_missing = 0
    speeches_empty = 0

    def generator():
        nonlocal protocols_in, speeches_out, protocols_start_missing, speeches_empty
        for prot in read_jsonl(input_file):
            protocols_in += 1

            any_speech = False
            start_found_local = True

            for speech in iter_speeches_from_protocol(prot):
                any_speech = True
                start_found_local = bool(speech.get("start_marker_found", True))

                if not str(speech.get("text_raw", "")).strip():
                    speeches_empty += 1
                    continue

                speeches_out += 1
                yield speech

                if limit is not None and speeches_out >= limit:
                    return

            if not start_found_local:
                protocols_start_missing += 1

            if not any_speech:
                protocols_start_missing += 1

    write_jsonl(generator(), out_data)

    stats_obj = {
        "protocols_in": protocols_in,
        "speeches_out": speeches_out,
        "protocols_start_marker_missing": protocols_start_missing,
        "speeches_empty_skipped": speeches_empty,
    }
    write_json(stats_obj, out_stats)

    manifest_obj = {
        "stage": "stage2_speeches_parsed",
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": str(input_file.resolve()),
        "output": str(out_data.resolve()),
        "parameters": {
            "limit": limit,
            "header_rule": "line endswith ':' AND (paren-header OR role-header OR role-hint) AND followed by speech-text",
            "start_rule": "first validated header line",
        },
        "stats": stats_obj,
    }
    write_json(manifest_obj, out_manifest)

    print(f"[OK] {input_file.name} -> {out_data} (protocols={protocols_in}, speeches={speeches_out}, start_missing={protocols_start_missing})")


def main():
    """Hauptfunktion: Parst Reden aus Stage-1-Protokollen."""
    parser = argparse.ArgumentParser(description="Stage 2: Reden aus Stage-1-Protokollen extrahieren.")
    parser.add_argument("--input", default=str(paths.STAGE1_DIR), help="Eingabedatei oder -verzeichnis (Standard: STAGE1_DIR).")
    parser.add_argument("--outdir", default=str(paths.STAGE2_DIR), help="Ausgabeverzeichnis (Standard: STAGE2_DIR).")
    parser.add_argument("--pattern", default="*.ndjson", help="Glob-Muster bei Verzeichnis-Input (Standard: *.ndjson).")
    parser.add_argument("--limit", type=int, default=None, help="Optional: Maximale Redenanzahl pro Lauf (zum Debuggen).")
    parser.add_argument("--output", default=None, help="Optional: Expliziter Ausgabepfad (nur bei Einzeldatei-Input).")
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)

    if input_path.is_dir():
        if args.output is not None:
            raise ValueError("--output ist nur bei Einzeldatei-Input erlaubt.")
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

    if not input_path.is_file():
        raise FileNotFoundError(f"Eingabedatei nicht gefunden: {input_path}")

    if args.output is None:
        out_data = outdir / input_path.name
        extra_dir = outdir / "extra"
    else:
        out_data = Path(args.output)
        extra_dir = out_data.parent / "extra"

    process_one_file(input_path, out_data=out_data, extra_dir=extra_dir, limit=args.limit)
    print(f"[DONE] Einzeldatei {input_path.name} verarbeitet")


if __name__ == "__main__":
    main()