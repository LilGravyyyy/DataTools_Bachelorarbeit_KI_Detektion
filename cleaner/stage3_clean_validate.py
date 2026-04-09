"""
Stage 3: Reden bereinigen, validieren und anreichern.

Liest Stage-2-Reden und fuehrt folgende Schritte durch:
- Whitespace- und Unicode-Normalisierung
- Sprecher-Parsing (Name, Partei, Rolle) via Heuristiken
- Extraktion von Zwischenrufen und Reaktionen aus Klammer-Bloecken
- Berechnung von Wort-/Zeichen-/Satzanzahl
- Markierung zu kurzer Reden (< min_words) als 'dropped'

Aufruf:
    python cleaner/stage3_clean_validate.py [--input DIR] [--outdir DIR] [--min-words 80]
"""

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from helper.io import read_jsonl, write_jsonl, write_json
from helper import paths

MIN_WORDS_DEFAULT = 80

# -----------------------------
# Regex / Schluesselwoerter
# -----------------------------

# Sprecher-Header: "Name (Klammerinhalt)" — greedy name matcht letzte Klammergruppe
# z.B. "Michael Brand (Fulda) (CDU/CSU)" -> name="Michael Brand (Fulda)", paren="CDU/CSU"
SPEAKER_PARENS_RE = re.compile(r"^(?P<name>.+)\s*\((?P<paren>[^()]+)\)\s*$")

# Satzgrenze: nach . ! ? gefolgt von Whitespace (fuer Satzanzahl-Schaetzung)
SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

# Klammer-Bloecke (Regieanweisungen und Zwischenrufe im Protokoll)
PAREN_BLOCK_RE = re.compile(r"\(([^()]*)\)")          # nicht-verschachtelt; robuste Baseline
DASH_SPLIT_RE = re.compile(r"\s+[–—-]\s+")         # trennt "A – B" oder "A - B"

# Verbaler Zwischenruf: "Name [Partei]: Text"
VERBAL_EVENT_RE = re.compile(
    r"^(?P<speaker>.+?)\s*\[(?P<party>[^\]]+)\]\s*:\s*(?P<text>.+)$"
)

NONVERBAL_KEYWORDS = (
    "Beifall",
    "Lachen",
    "Heiterkeit",
    "Widerspruch",
    "Zuruf",
    "Zwischenruf",
    "Gegenruf",
    "Unruhe",
    "Rufe",
    "Ordnungsruf",
    "Glocke",
)

ROLE_KEYWORDS = (
    "Bundesminister", "Bundesministerin",
    "Staatssekretär", "Staatssekretärin",
    "Parl.", "Parlamentar",
    "Präsident", "Präsidentin", "Vizepräsident", "Vizepräsidentin",
    "Abg.", "MdB",
    "Fraktionsvorsitz", "Fraktionsvorsitzende", "Fraktionsvorsitzender",
    "Berichterstatter", "Berichterstatterin",
)


# -----------------------------
# Hilfsfunktionen
# -----------------------------

def normalize_whitespace(text: str) -> str:
    """Normalisiert Whitespace: entfernt Trailing-Spaces, kollabiert Mehrfach-Leerzeilen."""
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = "\n".join(line.rstrip() for line in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def flatten_newlines(text: str) -> str:
    """Erzeugt eine einzeilige Textversion (alle Zeilenumbrueche durch Leerzeichen ersetzt)."""
    t = (text or "").replace("\u00A0", " ")
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()

def word_count(text: str) -> int:
    """Zaehlt die Woerter im Text via Unicode-Wortgrenzen."""
    return len(re.findall(r"\b\w+\b", text or "", flags=re.UNICODE))

def sentence_count(text: str) -> int:
    """
    Schätzt die Satzanzahl via Satzgrenzen-Regex (. ! ? gefolgt von Whitespace).
    Nur zur Filterung in der Pipeline – keine perfekte linguistische Segmentierung.
    IDE benötigt min. 20 Sätze; dieser Wert erlaubt Pre-Filtering vor dem Pipeline-Lauf.
    """
    parts = [s for s in SENT_BOUNDARY_RE.split((text or "").strip()) if s.strip()]
    return max(len(parts), 1) if parts else 0


# -----------------------------
# Sprecher-Parsing (robust)
# -----------------------------

def looks_like_role(paren: str) -> bool:
    """Prueft ob ein Klammer-Inhalt eine Rolle/Funktion beschreibt (z.B. 'Bundesministerin')."""
    p = (paren or "").strip()
    if not p:
        return False
    return any(k.lower() in p.lower() for k in ROLE_KEYWORDS)


def looks_like_party(paren: str) -> bool:
    """
    Erkennt Parteinamen ohne hartcodierte Parteiliste.
    Konservativ: Im Zweifelsfall False (wird als Rolle behandelt).
    """
    p = (paren or "").strip()
    if not p:
        return False

    # Eindeutig Rolle -> keine Partei
    if looks_like_role(p):
        return False

    # Partei-Labels sind in der Regel kurz
    if len(p) > 60:
        return False

    # Starke Indikatoren fuer Partei
    if "/" in p:
        return True
    if any(ch.isdigit() for ch in p):
        return True
    if p.lower() == "fraktionslos":
        return True
    if p.lower().startswith("gruppe "):
        return True
    if p.lower().startswith("die "):
        return True

    # Grossbuchstaben-Heuristik (fuer Abkuerzungen wie CDU, SPD)
    letters = [ch for ch in p if ch.isalpha()]
    if letters:
        upper_ratio = sum(ch.isupper() for ch in letters) / len(letters)
        if upper_ratio >= 0.6:
            return True

    return False


def parse_speaker(speaker_raw: str) -> tuple[str | None, str | None, str | None]:
    """
    Parst einen Sprecher-Header in Name, Partei und Rolle.

    Rueckgabe: (speaker_name, speaker_party, speaker_role)
    """
    s = (speaker_raw or "").replace("\u00A0", " ").strip().rstrip(":").strip()
    if not s or s == "__UNKNOWN__":
        return None, None, None

    m = SPEAKER_PARENS_RE.match(s)
    if m:
        name = m.group("name").strip()
        paren = m.group("paren").strip()

        # Orts-Klammer aus Name entfernen: "Michael Brand (Fulda)" -> "Michael Brand"
        name = re.sub(r"\s*\([^()]*\)\s*$", "", name).strip()

        if looks_like_party(paren):
            return name, paren, None
        return name, None, paren  # Fallback: Rolle/Funktion

    # Praesidium ohne Klammern (z.B. "Vizepräsidentin Petra Pau")
    if s.startswith(("Präsident", "Präsidentin", "Vizepräsident", "Vizepräsidentin")):
        return s, None, "Praesidium"

    return s, None, None


# -----------------------------
# Event-Parsing (Zwischenrufe / Reaktionen)
# -----------------------------

def classify_event(event_str: str) -> dict:
    """Klassifiziert einen Event-String als 'verbal' (Zwischenruf), 'nonverbal' (Beifall etc.) oder 'unknown'."""
    s = (event_str or "").strip()

    # Typ B: verbaler Zwischenruf ("Name [Partei]: Text")
    m = VERBAL_EVENT_RE.match(s)
    if m:
        return {
            "type": "verbal",
            "speaker": m.group("speaker").strip(),
            "party": m.group("party").strip(),
            "text": m.group("text").strip(),
            "raw": s,
        }

    # Typ A: nonverbale Regieanweisung (Beifall, Lachen etc.)
    if any(k.lower() in s.lower() for k in NONVERBAL_KEYWORDS):
        return {"type": "nonverbal", "raw": s}

    return {"type": "unknown", "raw": s}


def extract_paren_events(text: str) -> tuple[list[dict], str, int]:
    """
    Extrahiert und klassifiziert Klammer-Bloecke (Zwischenrufe, Reaktionen).

    - Findet alle (...)-Bloecke im Text
    - Teilt bei '–' (Mehrfach-Events pro Block)
    - Klassifiziert jeden Teil (verbal/nonverbal/unknown)
    - Entfernt die Klammer-Bloecke aus dem Text

    Rueckgabe: (events, bereinigter_text, anzahl_klammer_bloecke)
    """
    events: list[dict] = []
    paren_blocks = 0

    def repl(match: re.Match) -> str:
        nonlocal paren_blocks
        paren_blocks += 1
        inner = match.group(1).strip()
        parts = [p.strip() for p in DASH_SPLIT_RE.split(inner) if p.strip()]
        for p in parts:
            events.append(classify_event(p))
        return ""

    cleaned = PAREN_BLOCK_RE.sub(repl, text or "")
    return events, cleaned, paren_blocks


# -----------------------------
# Transformation
# -----------------------------

def transform_speech(rec: dict, min_words: int) -> dict:
    """
    Transformiert eine Roh-Rede: bereinigt Text, parst Sprecher,
    extrahiert Events, berechnet Statistiken und markiert zu kurze Reden.
    """
    speaker_raw = rec.get("speaker_raw", "") or ""
    text_raw = rec.get("text_raw", "") or ""

    name, party, role = parse_speaker(str(speaker_raw))

    events, tmp, paren_blocks = extract_paren_events(str(text_raw))
    cleaned = normalize_whitespace(tmp)

    flat = flatten_newlines(cleaned)
    wc = word_count(flat)
    cc = len(flat)
    sc = sentence_count(flat)

    events_total = len(events)
    events_verbal = sum(1 for e in events if e["type"] == "verbal")
    events_nonverbal = sum(1 for e in events if e["type"] == "nonverbal")
    events_unknown = sum(1 for e in events if e["type"] == "unknown")

    dropped = wc < min_words
    drop_reason = "too_short" if dropped else None

    return {
        "speech_id": rec.get("speech_id"),
        "protokoll_id": rec.get("protokoll_id"),
        "dokumentnummer": rec.get("dokumentnummer"),
        "datum": rec.get("datum"),

        "speaker_raw": speaker_raw,
        "speaker_name": name,
        "speaker_party": party,
        "speaker_role": role,

        "text_raw": text_raw,
        "text_clean": cleaned,
        "text_clean_flat": flat,
        "word_count": wc,
        "char_count": cc,
        "sentence_count": sc,

        "events_stats": {
            "paren_blocks": paren_blocks,
            "events_total": events_total,
            "events_verbal": events_verbal,
            "events_nonverbal": events_nonverbal,
            "events_unknown": events_unknown,
        },

        "dropped": dropped,
        "drop_reason": drop_reason,
    }


# -----------------------------
# Dateiverarbeitung
# -----------------------------

def process_one_file(
    input_file: Path,
    out_data: Path,
    extra_dir: Path,
    min_words: int,
    limit: Optional[int] = None,
) -> None:
    """Verarbeitet eine Stage-2-Datei: bereinigt, validiert und reichert die Reden an."""
    out_data.parent.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    out_stats = extra_dir / f"{input_file.stem}.stats.json"
    out_manifest = extra_dir / f"{input_file.stem}.manifest.json"

    speeches_in = 0
    speeches_out = 0
    dropped_too_short = 0

    total_paren_blocks = 0
    total_events = 0
    total_events_verbal = 0
    total_events_nonverbal = 0
    total_events_unknown = 0

    def generator():
        nonlocal speeches_in, speeches_out, dropped_too_short
        nonlocal total_paren_blocks, total_events, total_events_verbal, total_events_nonverbal, total_events_unknown

        for rec in read_jsonl(input_file):
            speeches_in += 1

            out = transform_speech(rec, min_words=min_words)

            es = out["events_stats"]
            total_paren_blocks += int(es["paren_blocks"])
            total_events += int(es["events_total"])
            total_events_verbal += int(es["events_verbal"])
            total_events_nonverbal += int(es["events_nonverbal"])
            total_events_unknown += int(es["events_unknown"])

            if out["dropped"]:
                dropped_too_short += 1

            speeches_out += 1
            yield out

            if limit is not None and speeches_out >= limit:
                return

    write_jsonl(generator(), out_data)

    stats_obj = {
        "speeches_in": speeches_in,
        "speeches_out": speeches_out,
        "dropped_too_short": dropped_too_short,
        "min_words": min_words,
        "events_aggregated": {
            "paren_blocks": total_paren_blocks,
            "events_total": total_events,
            "events_verbal": total_events_verbal,
            "events_nonverbal": total_events_nonverbal,
            "events_unknown": total_events_unknown,
        },
    }
    write_json(stats_obj, out_stats)

    manifest_obj = {
        "stage": "stage3_speeches_master",
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": str(input_file.resolve()),
        "output": str(out_data.resolve()),
        "parameters": {
            "min_words": min_words,
            "limit": limit,
            "speaker_parsing": "Name (paren); paren classified via role-keywords and party-like heuristics",
            "event_rule": "scan (...); split by '–'; verbal if 'Name [Party]:' else keyword->nonverbal",
        },
        "stats": stats_obj,
    }
    write_json(manifest_obj, out_manifest)

    print(f"[OK] {input_file.name} -> {out_data} (in={speeches_in}, out={speeches_out}, dropped={dropped_too_short})")


# -----------------------------
# CLI
# -----------------------------

def main():
    """Hauptfunktion: Bereinigt und validiert Stage-2-Reden."""
    parser = argparse.ArgumentParser(description="Stage 3: Reden bereinigen und validieren.")
    parser.add_argument("--input", default=str(paths.STAGE2_DIR), help="Eingabedatei oder -verzeichnis (Standard: STAGE2_DIR).")
    parser.add_argument("--outdir", default=str(paths.STAGE3_DIR), help="Ausgabeverzeichnis (Standard: STAGE3_DIR).")
    parser.add_argument("--pattern", default="*.ndjson", help="Glob-Muster bei Verzeichnis-Input (Standard: *.ndjson).")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS_DEFAULT, help="Minimale Woerteranzahl (kuerzere werden als dropped markiert).")
    parser.add_argument("--limit", type=int, default=None, help="Optional: Maximale Redenanzahl (zum Debuggen).")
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
            process_one_file(
                f,
                out_data=out_data,
                extra_dir=extra_dir,
                min_words=args.min_words,
                limit=args.limit,
            )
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

    process_one_file(
        input_path,
        out_data=out_data,
        extra_dir=extra_dir,
        min_words=args.min_words,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()