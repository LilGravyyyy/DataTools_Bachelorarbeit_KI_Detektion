"""
Einmaliges Hilfsskript: Benennt alle NDJSON- und Extra-Dateien in data/
so um, dass sie exakt den Dateinamen auf dem Server entsprechen.

Mapping (abgeleitet aus der Server-Ausgabe vom 2026-03-12):
  2018–2021  →  ID2026-03-12-T14-56__S{start}_E{end}.*
  2022       →  ID2026-03-12-T14-57___S{start}_E{end}.*   (3 Underscores!)
  2023–2026  →  ID2026-03-12-T14-57__S{start}_E{end}.*

Betrifft: stage0_raw, stage1_protocols_min, stage2_speeches_parsed,
          stage3_speeches_master  (jeweils Hauptordner + extra/)

Verwendung:
    python -m helper.rename_to_server_convention          # Dry-Run (nur Anzeige)
    python -m helper.rename_to_server_convention --apply   # Tatsächlich umbenennen
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STAGES = [
    "stage0_raw",
    "stage1_protocols_min",
    "stage2_speeches_parsed",
    "stage3_speeches_master",
]

# Regex: fängt beliebige ID-Präfixe ab und extrahiert den S-Datumsbereich
# Gruppen: (1) Trennzeichen+S..._E... Teil  (2) Startjahr  (3) Rest ab S inkl. Extension
PATTERN = re.compile(
    r"^ID[^_]*?(_{2,3})(S(\d{4})-\d{2}-\d{2}_E\d{4}-\d{2}-\d{2}\..+)$"
)


def server_name(start_year: int, s_suffix: str) -> str:
    """Erzeugt den neuen Dateinamen passend zur Server-Konvention."""
    if start_year <= 2021:
        return f"ID2026-03-12-T14-56__{s_suffix}"
    elif start_year == 2022:
        return f"ID2026-03-12-T14-57___{s_suffix}"   # dreifach!
    else:
        return f"ID2026-03-12-T14-57__{s_suffix}"


def collect_renames() -> list[tuple[Path, Path]]:
    """Sammelt alle nötigen Umbenennungen."""
    renames: list[tuple[Path, Path]] = []

    for stage in STAGES:
        dirs = [DATA_DIR / stage]
        extra = DATA_DIR / stage / "extra"
        if extra.is_dir():
            dirs.append(extra)

        for d in dirs:
            for f in sorted(d.iterdir()):
                if f.is_dir():
                    continue
                m = PATTERN.match(f.name)
                if not m:
                    continue
                start_year = int(m.group(3))
                s_suffix = m.group(2)          # z.B. "S2018-01-01_E2018-12-31.ndjson"
                new_name = server_name(start_year, s_suffix)
                if f.name != new_name:
                    renames.append((f, f.parent / new_name))

    return renames


def main() -> None:
    apply = "--apply" in sys.argv
    renames = collect_renames()

    if not renames:
        print("Keine Umbenennungen nötig – alle Dateien stimmen bereits überein.")
        return

    print(f"{'ANWENDEN' if apply else 'DRY-RUN'}: {len(renames)} Datei(en) werden umbenannt:\n")
    for old, new in renames:
        rel_old = old.relative_to(DATA_DIR)
        rel_new = new.relative_to(DATA_DIR)
        print(f"  {rel_old}")
        print(f"    → {rel_new}\n")

    if apply:
        for old, new in renames:
            old.rename(new)
        print("Fertig – alle Dateien umbenannt.")
    else:
        print("(Dry-Run – keine Änderungen. Mit --apply ausführen.)")


if __name__ == "__main__":
    main()
