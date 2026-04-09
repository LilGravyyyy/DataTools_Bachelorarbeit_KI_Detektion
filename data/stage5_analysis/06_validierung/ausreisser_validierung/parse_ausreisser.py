"""
Validierung ALLER validen Reden (380–7590 Wörter).

Prüft alle Reden auf typische Parsing-/Qualitätsprobleme und vergleicht
die VERDAECHTIG-Rate zwischen Ausreißern und Nicht-Ausreißern.

7 Checks: Ziffern-Anteil, Großbuchstaben, Sonderzeichen, längster Satz,
duplizierte Sätze, 5-Gramm-Wiederholung, Encoding-Probleme.

Ergebnis:
  - validierung_alle.csv        (alle 42k Reden mit Flags)
  - validierung_vergleich.txt   (Ausreißer vs. Nicht-Ausreißer Ratenvergleich)
"""

import json
import csv
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
AUSREISSER_CSV = BASE_DIR.parent / "ausreisser" / "ausreisser_uebersicht.csv"
DETECTOR_SCORES = BASE_DIR.parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
STAGE3_DIR = BASE_DIR.parents[2] / "stage3_speeches_master"
OUT_CSV = BASE_DIR / "validierung_alle.csv"
OUT_VERGLEICH = BASE_DIR / "validierung_vergleich.txt"

# Wordcount-Filter (gleich wie in ausreisser.py)
WORD_COUNT_MIN = 380
WORD_COUNT_MAX = 7590

# ---------------------------------------------------------------------------
# Schwellenwerte
# ---------------------------------------------------------------------------
THRESH_DIGIT_RATIO = 0.05
THRESH_UPPER_RATIO = 0.20
THRESH_SPECIAL_RATIO = 0.06
THRESH_MAX_SENT_WORDS = 150
THRESH_DUP_SENT_RATIO = 0.30
THRESH_NGRAM5_REPEAT_RATIO = 0.25
THRESH_ENCODING_ISSUE_RATIO = 0.005

MIN_FLAGS_VERDAECHTIG = 2

# Erwartete Non-ASCII-Zeichen im deutschen Parlamentstext
ALLOWED_NON_ASCII = set(
    "äöüÄÖÜß"
    "éèêëàâáíîïóôòúûùñç"
    "ÉÈÊËÀÂÁÍÎÏÓÔÒÚÛÙÑÇ"
    "\u00a0"
    "\u2013\u2014"
    "\u2018\u2019"
    "\u201c\u201d"
    "\u201e\u201f"
    "\u2026"
    "\u20ac"
    "\u00a7"
    "\u00b0"
    "\u00ab\u00bb"
    "\u2010\u2011\u2012"
    "\u00ad"
    "\u2002\u2003\u2009"
)

# ---------------------------------------------------------------------------
# CSV-Spalten
# ---------------------------------------------------------------------------
META_COLS = [
    "speech_id", "datum", "speaker_name", "speaker_party", "word_count",
    "speaker_role",
]
SCORE_COLS = ["ppl_median", "gltr_top10_frac", "bino_score", "n_detektoren_outlier"]
METRIC_COLS = [
    "digit_ratio", "upper_ratio", "special_char_ratio", "max_sent_words",
    "dup_sent_ratio", "ngram5_repeat_ratio", "encoding_issue_ratio",
]
FLAG_COLS = [
    "flag_digit_ratio", "flag_upper_ratio", "flag_special_char",
    "flag_max_sent", "flag_dup_sent", "flag_ngram_repeat", "flag_encoding",
]
OUTPUT_FIELDS = (
    META_COLS + SCORE_COLS + METRIC_COLS + FLAG_COLS
    + ["n_flags", "klassifikation", "text_vorschau"]
)


# ---------------------------------------------------------------------------
# Qualitätsprüfungen
# ---------------------------------------------------------------------------

def check_digit_ratio(text: str) -> tuple[bool, float]:
    """Anteil Ziffern an Gesamtzeichen."""
    if not text:
        return False, 0.0
    n_digits = sum(1 for c in text if c.isdigit())
    ratio = n_digits / len(text)
    return ratio > THRESH_DIGIT_RATIO, round(ratio, 4)


def check_upper_ratio(text: str) -> tuple[bool, float]:
    """Anteil Großbuchstaben an alphabetischen Zeichen."""
    n_alpha = 0
    n_upper = 0
    for c in text:
        if c.isalpha():
            n_alpha += 1
            if c.isupper():
                n_upper += 1
    if n_alpha == 0:
        return False, 0.0
    ratio = n_upper / n_alpha
    return ratio > THRESH_UPPER_RATIO, round(ratio, 4)


def check_special_char_ratio(text: str) -> tuple[bool, float]:
    """Anteil nicht-alphanumerischer, nicht-Whitespace-Zeichen."""
    if not text:
        return False, 0.0
    n_special = sum(1 for c in text if not c.isalnum() and not c.isspace())
    ratio = n_special / len(text)
    return ratio > THRESH_SPECIAL_RATIO, round(ratio, 4)


def check_max_sentence_length(text: str) -> tuple[bool, int]:
    """Maximale Satzlänge in Wörtern."""
    if not text:
        return False, 0
    sentences = re.split(r'[.!?]+\s+', text.strip())
    if not sentences:
        return False, 0
    max_words = max(len(s.split()) for s in sentences if s.strip())
    return max_words > THRESH_MAX_SENT_WORDS, max_words


def check_duplicate_sentences(text: str) -> tuple[bool, float]:
    """Anteil duplizierter Sätze (> 3 Wörter) an Gesamtsätzen."""
    if not text:
        return False, 0.0
    sentences = re.split(r'[.!?]+\s+', text.strip())
    sents = [s.strip().lower() for s in sentences if len(s.split()) > 3]
    if len(sents) < 3:
        return False, 0.0
    counts = Counter(sents)
    n_duplicated = sum(c - 1 for c in counts.values() if c > 1)
    ratio = n_duplicated / len(sents)
    return ratio > THRESH_DUP_SENT_RATIO, round(ratio, 4)


def check_ngram_repetition(text: str) -> tuple[bool, float]:
    """5-Gramm-Wiederholungsrate."""
    if not text:
        return False, 0.0
    words = text.lower().split()
    if len(words) < 10:
        return False, 0.0
    ngrams = [tuple(words[i:i+5]) for i in range(len(words) - 4)]
    if not ngrams:
        return False, 0.0
    counts = Counter(ngrams)
    excess = sum(c - 1 for c in counts.values() if c > 1)
    ratio = excess / len(ngrams)
    return ratio > THRESH_NGRAM5_REPEAT_RATIO, round(ratio, 4)


def check_encoding_issues(text: str) -> tuple[bool, float]:
    """Anteil unerwarteter Non-ASCII-Zeichen."""
    if not text:
        return False, 0.0
    n_unexpected = sum(
        1 for c in text
        if ord(c) > 127 and c not in ALLOWED_NON_ASCII
    )
    ratio = n_unexpected / len(text)
    return ratio > THRESH_ENCODING_ISSUE_RATIO, round(ratio, 6)


# ---------------------------------------------------------------------------
# Orchestrierung
# ---------------------------------------------------------------------------

def run_all_checks(text: str) -> dict:
    """Führt alle 7 Qualitätsprüfungen durch, gibt Metriken + Flags zurück."""
    f1, m1 = check_digit_ratio(text)
    f2, m2 = check_upper_ratio(text)
    f3, m3 = check_special_char_ratio(text)
    f4, m4 = check_max_sentence_length(text)
    f5, m5 = check_duplicate_sentences(text)
    f6, m6 = check_ngram_repetition(text)
    f7, m7 = check_encoding_issues(text)

    flags = [f1, f2, f3, f4, f5, f6, f7]
    n_flags = sum(flags)

    return {
        "digit_ratio": m1,
        "upper_ratio": m2,
        "special_char_ratio": m3,
        "max_sent_words": m4,
        "dup_sent_ratio": m5,
        "ngram5_repeat_ratio": m6,
        "encoding_issue_ratio": m7,
        "flag_digit_ratio": f1,
        "flag_upper_ratio": f2,
        "flag_special_char": f3,
        "flag_max_sent": f4,
        "flag_dup_sent": f5,
        "flag_ngram_repeat": f6,
        "flag_encoding": f7,
        "n_flags": n_flags,
        "klassifikation": "VERDAECHTIG" if n_flags >= MIN_FLAGS_VERDAECHTIG else "UNAUFFAELLIG",
    }


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------

def load_outlier_ids(csv_path: Path) -> set[str]:
    """Liest Ausreißer-IDs aus der Übersichts-CSV."""
    ids = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.add(row["speech_id"])
    return ids


def load_valid_speech_ids(ndjson_path: Path) -> dict[str, dict]:
    """Lädt alle speech_ids mit Wordcount 380–7590 aus detector_scores.ndjson."""
    valid = {}
    with open(ndjson_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("errors"):
                continue
            wc = rec.get("word_count", 0)
            if not isinstance(wc, (int, float)):
                continue
            if WORD_COUNT_MIN <= wc <= WORD_COUNT_MAX:
                valid[rec["speech_id"]] = {
                    "speech_id": rec["speech_id"],
                    "datum": rec.get("datum", ""),
                    "speaker_name": rec.get("speaker_name", ""),
                    "speaker_party": rec.get("speaker_party") or "",
                    "word_count": wc,
                    "ppl_median": rec.get("ppl_median", ""),
                    "gltr_top10_frac": rec.get("gltr_top10_frac", ""),
                    "bino_score": rec.get("bino_score", ""),
                }
    return valid


def load_stage3_records(stage3_dir: Path, target_ids: set[str]) -> dict[str, dict]:
    """Lädt Redetexte aus stage3 für die Ziel-IDs."""
    found = {}
    remaining = set(target_ids)
    for ndjson in sorted(stage3_dir.glob("*.ndjson")):
        n_before = len(found)
        with open(ndjson, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sid = rec.get("speech_id", "")
                if sid in remaining:
                    found[sid] = rec
                    remaining.discard(sid)
        n_found = len(found) - n_before
        print(f"    {ndjson.name}: {n_found} Reden gefunden")
    return found


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Validierung aller Reden (Ausreißer vs. Nicht-Ausreißer) ===\n")

    # 1. Ausreißer-IDs laden
    print(f"Lade Ausreißer-IDs aus {AUSREISSER_CSV.name} ...")
    outlier_ids = load_outlier_ids(AUSREISSER_CSV)
    print(f"  {len(outlier_ids)} Ausreißer-IDs.\n")

    # 2. Alle validen Speech-IDs + Metadaten aus detector_scores laden
    print(f"Lade valide Reden aus {DETECTOR_SCORES.name} ...")
    all_meta = load_valid_speech_ids(DETECTOR_SCORES)
    print(f"  {len(all_meta)} valide Reden ({WORD_COUNT_MIN}–{WORD_COUNT_MAX} Wörter).\n")

    # 3. Stage3-Texte für ALLE laden
    print(f"Lade Redetexte aus {STAGE3_DIR.name}/ ...")
    stage3_data = load_stage3_records(STAGE3_DIR, set(all_meta.keys()))
    print(f"  {len(stage3_data)} Texte gefunden.\n")

    missing = set(all_meta.keys()) - set(stage3_data.keys())
    if missing:
        print(f"  WARNUNG: {len(missing)} IDs nicht in stage3 gefunden.\n")

    # 4. Qualitätsprüfungen über ALLE Reden
    print("Analysiere alle Reden ...")
    results = []
    n_processed = 0
    for sid, meta in all_meta.items():
        rec = stage3_data.get(sid)
        if rec:
            text = rec.get("text_clean_flat") or rec.get("text_clean") or rec.get("text_raw") or ""
            speaker_role = rec.get("speaker_role") or ""
        else:
            text = ""
            speaker_role = ""

        checks = run_all_checks(text)
        is_outlier = sid in outlier_ids

        row = {
            "speech_id": sid,
            "datum": meta.get("datum", ""),
            "speaker_name": meta.get("speaker_name", ""),
            "speaker_party": meta.get("speaker_party", ""),
            "word_count": meta.get("word_count", ""),
            "speaker_role": speaker_role,
            "ppl_median": meta.get("ppl_median", ""),
            "gltr_top10_frac": meta.get("gltr_top10_frac", ""),
            "bino_score": meta.get("bino_score", ""),
            "ist_ausreisser": is_outlier,
            **checks,
            "text_vorschau": text[:300].replace("\n", " "),
        }
        results.append(row)

        n_processed += 1
        if n_processed % 10000 == 0:
            print(f"  ... {n_processed} Reden analysiert")

    print(f"  {n_processed} Reden analysiert.\n")

    # 5. Sortieren: verdächtigste zuerst
    results.sort(key=lambda r: (-r["n_flags"], r["speech_id"]))

    # 6. CSV schreiben
    output_fields = (
        META_COLS + SCORE_COLS[:-1]  # ohne n_detektoren_outlier
        + ["ist_ausreisser"] + METRIC_COLS + FLAG_COLS
        + ["n_flags", "klassifikation", "text_vorschau"]
    )
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=output_fields, quoting=csv.QUOTE_NONNUMERIC)
        w.writeheader()
        w.writerows(results)

    # 7. Vergleich: Ausreißer vs. Nicht-Ausreißer
    ausreisser = [r for r in results if r["ist_ausreisser"]]
    nicht_ausreisser = [r for r in results if not r["ist_ausreisser"]]

    n_verd_ausr = sum(1 for r in ausreisser if r["klassifikation"] == "VERDAECHTIG")
    n_verd_rest = sum(1 for r in nicht_ausreisser if r["klassifikation"] == "VERDAECHTIG")
    rate_ausr = n_verd_ausr / len(ausreisser) * 100 if ausreisser else 0
    rate_rest = n_verd_rest / len(nicht_ausreisser) * 100 if nicht_ausreisser else 0

    vergleich_lines = [
        "=== Vergleich: VERDAECHTIG-Rate ===",
        "",
        f"Ausreißer:       {n_verd_ausr:>5} / {len(ausreisser):>5}  = {rate_ausr:.2f}%",
        f"Nicht-Ausreißer: {n_verd_rest:>5} / {len(nicht_ausreisser):>5}  = {rate_rest:.2f}%",
        f"Gesamt:          {n_verd_ausr + n_verd_rest:>5} / {len(results):>5}  = {(n_verd_ausr + n_verd_rest) / len(results) * 100:.2f}%",
        "",
    ]

    # Flag-Verteilung pro Gruppe
    for label, group in [("Ausreißer", ausreisser), ("Nicht-Ausreißer", nicht_ausreisser)]:
        vergleich_lines.append(f"--- Flag-Verteilung: {label} ({len(group)} Reden) ---")
        fc = Counter()
        for r in group:
            for flag in FLAG_COLS:
                if r[flag]:
                    fc[flag] += 1
        for flag, count in fc.most_common():
            pct = count / len(group) * 100
            vergleich_lines.append(f"  {flag.replace('flag_', ''):20s}: {count:>5}  ({pct:.2f}%)")
        vergleich_lines.append("")

    vergleich_text = "\n".join(vergleich_lines)
    print(vergleich_text)

    with open(OUT_VERGLEICH, "w", encoding="utf-8") as f:
        f.write(vergleich_text + "\n")

    print(f"  Geschrieben: {OUT_CSV.name}")
    print(f"  Geschrieben: {OUT_VERGLEICH.name}")


if __name__ == "__main__":
    main()
