"""
Ausreißer-Erkennung für Detektor-Scores (nur Standardbibliothek).

Identifiziert Reden, deren Detektor-Scores signifikant vom Dichteband
der Mehrheit abweichen (IQR-Methode). Erzeugt pro Detektor eine CSV
sowie eine Gesamt-CSV mit allen Ausreißern.
"""

import json
import csv
import statistics
from pathlib import Path

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR.parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUT_DIR = BASE_DIR

# ---------------------------------------------------------------------------
# Detektor-Scores, die untersucht werden
# ---------------------------------------------------------------------------
DETECTOR_COLS = [
    "ppl_median",
    "gltr_top10_frac",
    "bino_score",
]

META_COLS = ["speech_id", "datum", "speaker_name", "speaker_party", "word_count"]

# Nur Reden innerhalb des validen Wordcount-Bereichs
WORD_COUNT_MIN = 380
WORD_COUNT_MAX = 7590

IQR_FACTOR = 1.5


def quantile(sorted_vals: list[float], q: float) -> float:
    """Lineare Interpolation (wie numpy default)."""
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(pos)
    hi = lo + 1
    frac = pos - lo
    if hi >= n:
        return sorted_vals[lo]
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def load_data(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    print(f"Lade Daten aus {DATA_FILE} ...")
    records = load_data(DATA_FILE)
    print(f"  {len(records)} Reden geladen.\n")

    # Nur Reden ohne Fehler und im validen Wordcount-Bereich (380–7590)
    records = [
        r for r in records
        if not r.get("errors")
        and isinstance(r.get("word_count"), (int, float))
        and WORD_COUNT_MIN <= r["word_count"] <= WORD_COUNT_MAX
    ]
    print(f"  {len(records)} Reden nach Filter (keine Fehler, {WORD_COUNT_MIN}–{WORD_COUNT_MAX} Wörter).\n")

    all_outlier_ids: set[str] = set()
    # speech_id -> {detektor: True/False, ...}
    outlier_flags: dict[str, dict[str, bool]] = {}
    # Für Gesamt-CSV
    summary_rows: list[dict] = []

    for col in DETECTOR_COLS:
        # Werte sammeln (nur gültige numerische)
        vals_with_idx: list[tuple[int, float]] = []
        for i, r in enumerate(records):
            v = r.get(col)
            if v is not None:
                try:
                    vals_with_idx.append((i, float(v)))
                except (ValueError, TypeError):
                    pass

        if not vals_with_idx:
            print(f"  WARNUNG: Keine Werte für '{col}' – übersprungen.")
            continue

        sorted_vals = sorted(v for _, v in vals_with_idx)
        q1 = quantile(sorted_vals, 0.25)
        q3 = quantile(sorted_vals, 0.75)
        iqr = q3 - q1
        lower = q1 - IQR_FACTOR * iqr
        upper = q3 + IQR_FACTOR * iqr

        outliers = []
        for idx, val in vals_with_idx:
            if val < lower or val > upper:
                outliers.append((idx, val))

        n_total = len(vals_with_idx)
        pct = len(outliers) / n_total * 100
        print(f"  {col}: {len(outliers)} Ausreißer ({pct:.2f}%)  "
              f"[Grenzen: {lower:.6f} – {upper:.6f}]")

        # Pro-Detektor-CSV schreiben
        det_rows = []
        for idx, val in outliers:
            r = records[idx]
            sid = r["speech_id"]
            all_outlier_ids.add(sid)
            outlier_flags.setdefault(sid, {})[col] = True

            row = {c: r.get(c, "") for c in META_COLS}
            row[col] = val
            row["iqr_lower"] = lower
            row["iqr_upper"] = upper
            det_rows.append(row)

            summary_rows.append({
                **{c: r.get(c, "") for c in META_COLS},
                "detektor": col,
                "score_value": val,
                "iqr_lower": lower,
                "iqr_upper": upper,
            })

        det_rows.sort(key=lambda x: x[col], reverse=True)
        det_path = OUT_DIR / f"ausreisser_{col}.csv"
        fieldnames = META_COLS + [col, "iqr_lower", "iqr_upper"]
        with open(det_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_NONNUMERIC)
            w.writeheader()
            w.writerows(det_rows)

    # Gesamt-CSV
    summary_rows.sort(key=lambda x: (x["speech_id"], x["detektor"]))
    summary_path = OUT_DIR / "ausreisser_gesamt.csv"
    summary_fields = META_COLS + ["detektor", "score_value", "iqr_lower", "iqr_upper"]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields, quoting=csv.QUOTE_NONNUMERIC)
        w.writeheader()
        w.writerows(summary_rows)

    # Übersichts-CSV: eine Zeile pro Rede
    overview_rows = []
    for r in records:
        sid = r["speech_id"]
        if sid not in all_outlier_ids:
            continue
        row = {c: r.get(c, "") for c in META_COLS}
        for col in DETECTOR_COLS:
            row[col] = r.get(col, "")
            row[f"{col}_outlier"] = outlier_flags.get(sid, {}).get(col, False)
        row["n_detektoren_outlier"] = sum(
            1 for col in DETECTOR_COLS
            if outlier_flags.get(sid, {}).get(col, False)
        )
        overview_rows.append(row)

    overview_rows.sort(key=lambda x: x["n_detektoren_outlier"], reverse=True)
    flag_cols = [f"{c}_outlier" for c in DETECTOR_COLS]
    overview_fields = META_COLS + DETECTOR_COLS + flag_cols + ["n_detektoren_outlier"]
    overview_path = OUT_DIR / "ausreisser_uebersicht.csv"
    with open(overview_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=overview_fields, quoting=csv.QUOTE_NONNUMERIC)
        w.writeheader()
        w.writerows(overview_rows)

    print(f"\n  Insgesamt {len(all_outlier_ids)} einzigartige Reden als Ausreißer identifiziert.")
    print(f"\n  Dateien geschrieben:")
    print(f"    - {summary_path.name}  (alle Ausreißer, eine Zeile pro Rede x Detektor)")
    print(f"    - {overview_path.name}  (eine Zeile pro Rede, Flags pro Detektor)")
    for col in DETECTOR_COLS:
        print(f"    - ausreisser_{col}.csv")


if __name__ == "__main__":
    main()
